#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;

namespace {

/// Рекурсивно клонирует цепочку вычислений `val` в точку `builder`,
/// останавливаясь на уже доступных значениях (аргументы цикла, константы,
/// значения вне стадий и операции чтения `bufferization.to_tensor`).
Value cloneComputationSlice(Value val, OpBuilder &builder, IRMapping &mapping,
                            SmallVectorImpl<bufferization::ToTensorOp> &sourceReads) {
  if (Value mapped = mapping.lookupOrNull(val))
    return mapped;

  Operation *defOp = val.getDefiningOp();
  if (!defOp) {
    // BlockArgument (например, iter_args цикла или аргумент функции)
    return val;
  }

  // Если дошли до чтения из входного буфера (например, tightly_coupled_buffer),
  // клонируем само чтение (вместе с memory_space_cast) и запоминаем его
  if (auto toTensor = dyn_cast<bufferization::ToTensorOp>(defOp)) {
    Value buf = toTensor.getBuffer();
    if (auto castOp = buf.getDefiningOp<memref::MemorySpaceCastOp>()) {
      auto newCast = builder.create<memref::MemorySpaceCastOp>(
          castOp.getLoc(), castOp.getType(), castOp.getSource());
      mapping.map(castOp.getResult(), newCast.getResult());
      buf = newCast.getResult();
    }
    auto newToTensor = builder.create<bufferization::ToTensorOp>(
        toTensor.getLoc(), toTensor.getType(), buf,
        toTensor.getRestrict(), toTensor.getWritable());
    mapping.map(val, newToTensor.getResult());
    sourceReads.push_back(toTensor);
    return newToTensor.getResult();
  }

  // Если операция находится за пределами стадий (вне scf.for или до scf.if),
  // её результат можно использовать напрямую без клонирования
  if (!defOp->getParentOfType<scf::IfOp>()) {
    return val;
  }

  // Рекурсивно клонируем операнды (для arith.mulf, math.exp, linalg.broadcast и т.д.)
  for (Value operand : defOp->getOperands()) {
    cloneComputationSlice(operand, builder, mapping, sourceReads);
  }

  // Клонируем саму операцию (включая вложенные регионы, например у linalg.reduce)
  Operation *clonedOp = builder.clone(*defOp, mapping);
  for (unsigned i = 0; i < defOp->getNumResults(); ++i) {
    mapping.map(defOp->getResult(i), clonedOp->getResult(i));
  }
  return mapping.lookup(val);
}

struct ReuseUBBuffersPass
    : public PassWrapper<ReuseUBBuffersPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ReuseUBBuffersPass)

  StringRef getArgument() const final { return "hivm-reuse-ub-buffers"; }
  StringRef getDescription() const final {
    return "Eliminates intermediate 2D UB buffers (depth=1 and ping-pong depth=2) via recomputation.";
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    bool globalChanged = false;

    module.walk([&](scf::ForOp mainLoop) {
      SmallVector<scf::IfOp, 8> stageIfs;
      for (Operation &op : mainLoop.getBody()->without_terminator()) {
        if (auto ifOp = dyn_cast<scf::IfOp>(&op)) {
          stageIfs.push_back(ifOp);
        }
      }

      if (stageIfs.size() < 2)
        return;

      // Карта: промежуточный memref::AllocOp -> тензор-источник, который в него пишется
      DenseMap<Operation *, Value> tempAllocToSourceTensor;
      // Все операции copy, записывающие данные в эти временные буферы
      SmallVector<Operation *, 16> copiesToErase;
      // Набор всех временных аллокаций, подлежащих удалению
      SmallPtrSet<Operation *, 8> tempAllocs;

      // 1. Сканируем все стадии и находим записи в 2D f32 UB-буферы (как depth=1, так и ping-pong)
      for (scf::IfOp stageIf : stageIfs) {
        stageIf.getThenRegion().walk([&](Operation *op) {
          if (!op->getName().getStringRef().contains("copy") || op->getNumOperands() < 2)
            return;

          Value src = op->getOperand(0);
          Value dst = op->getOperand(1);

          auto tensorType = dyn_cast<RankedTensorType>(src.getType());
          if (!tensorType || tensorType.getRank() != 2 || !tensorType.getElementType().isF32())
            return;

          // Прослеживаем dst до memref.alloc
          Value curMemref = dst;
          if (auto castOp = curMemref.getDefiningOp<memref::MemorySpaceCastOp>()) {
            curMemref = castOp.getSource();
          }

          auto allocOp = curMemref.getDefiningOp<memref::AllocOp>();
          if (!allocOp)
            return;

          // Пропускаем аппаратно привязанные буферы (tightly_coupled_buffer)
          bool isTightlyCoupled = false;
          for (Operation *user : allocOp->getUsers()) {
            if (user->hasAttr("hivm.tightly_coupled_buffer")) {
              isTightlyCoupled = true;
              break;
            }
          }
          if (isTightlyCoupled)
            return;

          tempAllocToSourceTensor[allocOp] = src;
          copiesToErase.push_back(op);
          tempAllocs.insert(allocOp);
        });
      }

      if (tempAllocs.empty())
        return;

      // 2. Ищем во всех стадиях места чтения из найденных tempAllocs (depth=1 или ping-pong scf.if)
      SmallVector<Operation *, 16> syncOpsToMove;
      Operation *lastRecomputedOp = nullptr;
      bool loopChanged = false;

      for (scf::IfOp stageIf : stageIfs) {
        Block &thenBlock = stageIf.getThenRegion().front();

        // Случай А: Ping-pong чтение (scf.if %cond -> tensor<128x128xf32> { to_tensor %ping } else { to_tensor %pong })
        SmallVector<scf::IfOp, 8> innerIfs;
        thenBlock.walk([&](scf::IfOp innerIf) {
          if (innerIf != stageIf && innerIf.getNumResults() == 1) {
            if (auto rType = dyn_cast<RankedTensorType>(innerIf.getResult(0).getType())) {
              if (rType.getRank() == 2 && rType.getElementType().isF32()) {
                innerIfs.push_back(innerIf);
              }
            }
          }
        });

        for (scf::IfOp innerIf : innerIfs) {
          // Проверяем, читает ли ветка then из нашего tempAlloc
          Operation *matchedAlloc = nullptr;
          innerIf.getThenRegion().walk([&](bufferization::ToTensorOp tt) {
            Value buf = tt.getBuffer();
            if (auto castOp = buf.getDefiningOp<memref::MemorySpaceCastOp>())
              buf = castOp.getSource();
            if (auto allocOp = buf.getDefiningOp<memref::AllocOp>()) {
              if (tempAllocs.contains(allocOp))
                matchedAlloc = allocOp;
            }
          });

          if (!matchedAlloc)
            continue;

          Value sourceTensor = tempAllocToSourceTensor[matchedAlloc];
          OpBuilder builder(innerIf);
          IRMapping mapping;
          SmallVector<bufferization::ToTensorOp, 4> sourceReads;

          Value recomputed = cloneComputationSlice(sourceTensor, builder, mapping, sourceReads);
          innerIf.getResult(0).replaceAllUsesWith(recomputed);
          innerIf.erase();

          if (Operation *def = recomputed.getDefiningOp())
            lastRecomputedOp = def;

          // Находим sync_block_set, которые освобождали исходные tightly_coupled_buffer в стадии-производителе
          for (bufferization::ToTensorOp origRead : sourceReads) {
            if (auto prodStage = origRead->getParentOfType<scf::IfOp>()) {
              for (Operation &op : prodStage.getThenRegion().front()) {
                if (op.getName().getStringRef().contains("sync_block_set")) {
                  if (auto flagAttr = op.getAttrOfType<IntegerAttr>("flag")) {
                    int64_t flag = flagAttr.getInt();
                    // Флаги 3, 4, 5, 6 отвечают за синхронизацию UB <-> FIX (Cube)
                    if (flag >= 3 && flag <= 6) {
                      syncOpsToMove.push_back(&op);
                    }
                  }
                }
              }
            }
          }

          loopChanged = true;
        }

        // Случай Б: Одиночное чтение (depth = 1, прямой bufferization.to_tensor в теле стадии)
        SmallVector<bufferization::ToTensorOp, 8> directReads;
        for (Operation &op : thenBlock) {
          if (auto tt = dyn_cast<bufferization::ToTensorOp>(&op)) {
            Value buf = tt.getBuffer();
            if (auto castOp = buf.getDefiningOp<memref::MemorySpaceCastOp>())
              buf = castOp.getSource();
            if (auto allocOp = buf.getDefiningOp<memref::AllocOp>()) {
              if (tempAllocs.contains(allocOp))
                directReads.push_back(tt);
            }
          }
        }

        for (bufferization::ToTensorOp tt : directReads) {
          Value buf = tt.getBuffer();
          if (auto castOp = buf.getDefiningOp<memref::MemorySpaceCastOp>())
            buf = castOp.getSource();
          Operation *matchedAlloc = buf.getDefiningOp();

          Value sourceTensor = tempAllocToSourceTensor[matchedAlloc];
          OpBuilder builder(tt);
          IRMapping mapping;
          SmallVector<bufferization::ToTensorOp, 4> sourceReads;

          Value recomputed = cloneComputationSlice(sourceTensor, builder, mapping, sourceReads);
          tt.replaceAllUsesWith(recomputed);
          tt.erase();

          if (Operation *def = recomputed.getDefiningOp())
            lastRecomputedOp = def;

          for (bufferization::ToTensorOp origRead : sourceReads) {
            if (auto prodStage = origRead->getParentOfType<scf::IfOp>()) {
              for (Operation &op : prodStage.getThenRegion().front()) {
                if (op.getName().getStringRef().contains("sync_block_set")) {
                  if (auto flagAttr = op.getAttrOfType<IntegerAttr>("flag")) {
                    int64_t flag = flagAttr.getInt();
                      if (flag >= 3 && flag <= 6) {
                        syncOpsToMove.push_back(&op);
                      }
                    }
                  }
                }
}
}
loopChanged = true;
}
}
if (!loopChanged)
return;
// 3. Переносим барьеры освобождения tightly_coupled_buffer после последнего перевычисления
if (lastRecomputedOp) {
for (Operation *syncOp : syncOpsToMove) {
if (syncOp->getBlock() != lastRecomputedOp->getBlock()) {
syncOp->moveAfter(lastRecomputedOp);
}
}
}
// 4. Удаляем операции записи во временные буферы и пустые ping-pong scf.if
for (Operation *copyOp : copiesToErase) {
Block *parentBlock = copyOp->getBlock();
copyOp->erase();
// Если copy был внутри ping-pong scf.if и обе ветки стали пустыми — удаляем scf.if
if (auto parentIf = dyn_cast_or_nullscf::IfOp(parentBlock->getParentOp())) {
if (parentIf.getNumResults() == 0 &&
parentIf.getThenRegion().front().without_terminator().empty() &&
(parentIf.getElseRegion().empty() ||
parentIf.getElseRegion().front().without_terminator().empty())) {
parentIf.erase();
}
}
}
// 5. Удаляем ставшие неиспользуемыми memory_space_cast и memref.alloc
for (Operation *allocOp : tempAllocs) {
for (Operation *user : llvm::make_early_inc_range(allocOp->getUsers())) {
if (user->use_empty())
user->erase();
}
if (allocOp->use_empty())
allocOp->erase();
}
llvm::errs() << "[ReuseUBBuffersPass] Eliminated " << tempAllocs.size()
<< " intermediate 128x128 UB buffers!\n";
globalChanged = true;
});
if (!globalChanged) {
llvm::errs() << "[ReuseUBBuffersPass] Finished on ModuleOp with NO changes.\n";
}
}
};
} // namespace
std::unique_ptr<Pass> createReuseUBBuffersPass() {
    return std::make_unique<ReuseUBBuffersPass>();
}