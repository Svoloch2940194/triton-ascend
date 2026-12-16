#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/SmallVector.h"

using namespace mlir;

namespace {

/// Структура для хранения распознанного паттерна в scf.if %158:
/// res = v_block1 + (v_block0 + acc * broadcast(scale0)) * broadcast(scale1)
struct AttentionOutputUpdatePattern {
  arith::AddFOp rootAddOp;   // %169 = addf %164, %168
  arith::MulFOp outerMulOp;  // %168 = mulf %167, %broadcasted_75
  arith::AddFOp innerAddOp;  // %167 = addf %165, %166
  arith::MulFOp innerMulOp;  // %166 = mulf %arg17, %broadcasted_74
  linalg::BroadcastOp brc0;  // %broadcasted_74 = broadcast %163
  linalg::BroadcastOp brc1;  // %broadcasted_75 = broadcast %162

  Value acc;      // %arg17 : tensor<128x128xf32> (аккумулятор O)
  Value vBlock0;  // %165   : tensor<128x128xf32> (P0 * V0)
  Value vBlock1;  // %164   : tensor<128x128xf32> (P1 * V1)
  Value scale0;   // %163   : tensor<128xf32>     (коррекция старого O)
  Value scale1;   // %162   : tensor<128xf32>     (коррекция до нового max)
};

/// Вспомогательная функция: извлекает 1D вектор из linalg.broadcast(dims=[1])
static linalg::BroadcastOp matchBroadcastDim1(Value val) {
  auto brc = val.getDefiningOp<linalg::BroadcastOp>();
  if (!brc)
    return nullptr;
  ArrayRef<int64_t> dims = brc.getDimensions();
  if (dims.size() != 1 || dims[0] != 1)
    return nullptr;
  auto srcType = dyn_cast<RankedTensorType>(brc.getInput().getType());
  auto dstType = dyn_cast<RankedTensorType>(brc.getResult()[0].getType());
  if (!srcType || !dstType || srcType.getRank() != 1 || dstType.getRank() != 2)
    return nullptr;
  return brc;
}

/// Распознает паттерн обновления аккумулятора в scf.if %158
static std::optional<AttentionOutputUpdatePattern>
matchPattern(arith::AddFOp rootAdd) {
  AttentionOutputUpdatePattern pat;
  pat.rootAddOp = rootAdd;

  // Проверяем операнды %169 = addf(%164, %168) (коммутативно)
  arith::MulFOp mul1 = rootAdd.getLhs().getDefiningOp<arith::MulFOp>();
  Value v1 = rootAdd.getRhs();
  if (!mul1) {
    mul1 = rootAdd.getRhs().getDefiningOp<arith::MulFOp>();
    v1 = rootAdd.getLhs();
  }
  if (!mul1 || !mul1->hasOneUse())
    return std::nullopt;

  pat.outerMulOp = mul1;
  pat.vBlock1 = v1;

  // Проверяем операнды %168 = mulf(%167, %broadcasted_75)
  linalg::BroadcastOp brc1 = matchBroadcastDim1(mul1.getRhs());
  Value add0Val = mul1.getLhs();
  if (!brc1) {
    brc1 = matchBroadcastDim1(mul1.getLhs());
    add0Val = mul1.getRhs();
  }
  auto add0 = add0Val.getDefiningOp<arith::AddFOp>();
  if (!brc1 || !add0 || !add0->hasOneUse())
    return std::nullopt;

  pat.brc1 = brc1;
  pat.scale1 = brc1.getInput();
  pat.innerAddOp = add0;

  // Проверяем операнды %167 = addf(%165, %166)
  arith::MulFOp mul0 = add0.getRhs().getDefiningOp<arith::MulFOp>();
  Value v0 = add0.getLhs();
  if (!mul0) {
    mul0 = add0.getLhs().getDefiningOp<arith::MulFOp>();
    v0 = add0.getRhs();
  }
  if (!mul0 || !mul0->hasOneUse())
    return std::nullopt;

  pat.innerMulOp = mul0;
  pat.vBlock0 = v0;

  // Проверяем операнды %166 = mulf(%arg17, %broadcasted_74)
  linalg::BroadcastOp brc0 = matchBroadcastDim1(mul0.getRhs());
  Value acc = mul0.getLhs();
  if (!brc0) {
    brc0 = matchBroadcastDim1(mul0.getLhs());
    acc = mul0.getRhs();
  }
  if (!brc0)
    return std::nullopt;

  pat.brc0 = brc0;
  pat.scale0 = brc0.getInput();
  pat.acc = acc;

  return pat;
}

struct FuseOutputUpdatePass
    : public PassWrapper<FuseOutputUpdatePass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FuseOutputUpdatePass)

  /// Если false — генерирует linalg.generic (для запуска до понижения linalg).
  /// Если true  — генерирует легальные в BiShengHIR операции hivm.hir.vmul/vadd
  ///              с прямым broadcast и записью в outs(%acc).
  bool emitHIVM = true;

  StringRef getArgument() const final { return "fuse-attention-output-update"; }

  StringRef getDescription() const final {
    return "Сливает broadcast + mulf + addf + mulf + addf в scf.if %158 с "
           "переиспользованием аккумулятора %arg17 в качестве outs";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<linalg::LinalgDialect, arith::ArithDialect,
                    tensor::TensorDialect, hivm::HIVMDialect>();
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();

    SmallVector<AttentionOutputUpdatePattern> matches;
    module.walk([&](arith::AddFOp addOp) {
      if (auto pat = matchPattern(addOp)) {
        matches.push_back(*pat);
      }
    });

    for (AttentionOutputUpdatePattern &pat : matches) {
      OpBuilder builder(pat.rootAddOp);
      Location loc = pat.rootAddOp.getLoc();
      auto tensorType = cast<RankedTensorType>(pat.acc.getType());

      Value fusedResult;

      if (!emitHIVM) {
        // Вариант 1: Единый linalg.generic с ins(%acc, %v0, %v1, %s0, %s1) и outs(%acc)
        // Индексные отображения:
        // (d0, d1) -> (d0, d1) для 2D тензоров (%acc, %v0, %v1)
        // (d0, d1) -> (d0)     для 1D векторов (%s0, %s1) — бродкаст без выделения памяти!
        AffineMap map2D = builder.getMultiDimIdentityMap(2);
        AffineMap map1D = AffineMap::get(
            2, 0, builder.getAffineDimExpr(0), builder.getContext());

        SmallVector<AffineMap> indexingMaps = {map2D, map2D, map2D,
                                               map1D, map1D, map2D};
        SmallVector<utils::IteratorType> iterTypes(
            2, utils::IteratorType::parallel);

        auto genericOp = linalg::GenericOp::create(
            builder, loc, TypeRange{tensorType},
            ValueRange{pat.acc, pat.vBlock0, pat.vBlock1, pat.scale0,
                       pat.scale1},
            ValueRange{pat.acc}, // Пишем результат прямо поверх %arg17!
            indexingMaps, iterTypes,
            [](OpBuilder &b, Location nestedLoc, ValueRange args) {
              // args[0]=acc, args[1]=v0, args[2]=v1, args[3]=s0, args[4]=s1
              Value m0 = arith::MulFOp::create(b, nestedLoc, args[0], args[3]);
              Value a0 = arith::AddFOp::create(b, nestedLoc, args[1], m0);
              Value m1 = arith::MulFOp::create(b, nestedLoc, a0, args[4]);
              Value a1 = arith::AddFOp::create(b, nestedLoc, args[2], m1);
              linalg::YieldOp::create(b, nestedLoc, a1);
            });

        fusedResult = genericOp.getResult(0);
      } else {
        // Вариант 2 (для BiShengHIR): используем нативные hivm.hir.vmul / vadd
        // с атрибутом broadcast = [1] и записью результата в %acc (in-place),
        // полностью исключая материализацию 128x128xf32 под broadcast и промежуточные тензоры!
        DenseI64ArrayAttr brcDims = builder.getDenseI64ArrayAttr({1});

        // Шаг 1: %acc = vmul(%acc, %scale0) broadcast = outs(%acc)
        auto step1 = hivm::VMulOp::create(
            builder, loc, TypeRange{tensorType},
            ValueRange{pat.acc, pat.scale0}, ValueRange{pat.acc},
            /*transpose=*/DenseI64ArrayAttr(), /*broadcast=*/brcDims);
        Value res1 = step1->getResult(0);

        // Шаг 2: %acc = vadd(%vBlock0, %acc) outs(%acc)
        auto step2 = hivm::VAddOp::create(
            builder, loc, TypeRange{tensorType},
            ValueRange{pat.vBlock0, res1}, ValueRange{res1});
        Value res2 = step2->getResult(0);

        // Шаг 3: %acc = vmul(%acc, %scale1) broadcast = outs(%acc)
        auto step3 = hivm::VMulOp::create(
            builder, loc, TypeRange{tensorType},
            ValueRange{res2, pat.scale1}, ValueRange{res2},
            /*transpose=*/DenseI64ArrayAttr(), /*broadcast=*/brcDims);
        Value res3 = step3->getResult(0);

        // Шаг 4: %acc = vadd(%vBlock1, %acc) outs(%acc)
        auto step4 = hivm::VAddOp::create(
            builder, loc, TypeRange{tensorType},
            ValueRange{pat.vBlock1, res3}, ValueRange{res3});

        fusedResult = step4->getResult(0);
      }

      // Заменяем корень %169 на результат слияния
      pat.rootAddOp.getResult().replaceAllUsesWith(fusedResult);

      // Удаляем старые промежуточные операции и мертвые broadcast/empty снизу вверх
      pat.rootAddOp.erase();
      pat.outerMulOp.erase();
      pat.innerAddOp.erase();
      pat.innerMulOp.erase();

      if (pat.brc1->use_empty()) {
        Value empty1 = pat.brc1.getInit();
        pat.brc1.erase();
        if (auto emptyOp = empty1.getDefiningOp<tensor::EmptyOp>()) {
          if (emptyOp->use_empty())
            emptyOp.erase();
        }
      }
      if (pat.brc0->use_empty()) {
        Value empty0 = pat.brc0.getInit();
        pat.brc0.erase();
        if (auto emptyOp = empty0.getDefiningOp<tensor::EmptyOp>()) {
          if (emptyOp->use_empty())
            emptyOp.erase();
        }
      }
    }
  }
};

} // namespace

std::unique_ptr<Pass> createFuseOutputUpdatePass() {
  return std::make_unique<FuseOutputUpdatePass>();
}
