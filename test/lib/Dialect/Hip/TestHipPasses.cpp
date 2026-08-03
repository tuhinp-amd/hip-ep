/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "Dialect/Hip/TestHipPasses.h"

#include "hip/Dialect/IR/HipDialect.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"

#include <iterator>

namespace {

void injectUnsupportedGqaFeature(mlir::hip::GqaOp op, llvm::StringRef kind) {
  mlir::MLIRContext *context = op.getContext();
  if (kind == "softcap") {
    op->setAttr("softcap",
                mlir::FloatAttr::get(mlir::Float32Type::get(context), 1.0));
  } else if (kind == "rotary_interleaved") {
    op->setAttr("rotary_interleaved",
                mlir::IntegerAttr::get(mlir::IntegerType::get(context, 64), 1));
  } else if (kind == "per_tensor") {
    op->setAttr("k_quant_type", mlir::StringAttr::get(context, "PER_TENSOR"));
    op->setAttr("v_quant_type", mlir::StringAttr::get(context, "PER_TENSOR"));
  } else if (kind == "int4") {
    op->setAttr("kv_cache_bit_width",
                mlir::IntegerAttr::get(mlir::IntegerType::get(context, 64), 4));
  } else if (kind == "mixed_scheme") {
    op->setAttr("v_quant_type", mlir::StringAttr::get(context, "NONE"));
  } else if (kind == "mixed_dtype") {
    mlir::Value pastValue = op.getPastValue();
    auto shapedType = mlir::cast<mlir::ShapedType>(pastValue.getType());
    pastValue.setType(shapedType.clone(mlir::Float16Type::get(context)));
  }
}

class TestMalformedReifyOp final
    : public mlir::Op<TestMalformedReifyOp, mlir::OpTrait::ZeroOperands,
                      mlir::OpTrait::VariadicResults,
                      mlir::ReifyRankedShapedTypeOpInterface::Trait> {
public:
  using Op::Op;

  static llvm::StringRef getOperationName() {
    return "hip.test_malformed_reify";
  }
  static llvm::ArrayRef<llvm::StringRef> getAttributeNames() {
    static const llvm::StringRef names[] = {"kind"};
    return names;
  }

  mlir::LogicalResult
  reifyResultShapes(mlir::OpBuilder &builder,
                    mlir::ReifiedRankedShapedTypeDims &reified) {
    auto kind = (*this)->getAttrOfType<mlir::StringAttr>("kind");
    if (!kind)
      return emitOpError("requires a string 'kind' attribute");

    reified.clear();
    if (kind.getValue() == "result_count")
      return mlir::success();
    if (kind.getValue() == "rank") {
      reified.push_back({builder.getIndexAttr(1)});
      return mlir::success();
    }
    if (kind.getValue() == "static_contradiction") {
      reified.push_back({builder.getIndexAttr(3), builder.getIndexAttr(4)});
      return mlir::success();
    }
    if (kind.getValue() == "negative_extent") {
      reified.push_back({builder.getIndexAttr(-2)});
      return mlir::success();
    }
    if (kind.getValue() == "mixed_results") {
      reified.push_back({builder.getIndexAttr(2), builder.getIndexAttr(4)});
      reified.emplace_back();
      reified.emplace_back();
      return mlir::success();
    }
    return emitOpError("unknown malformed-reifier fixture kind '")
           << kind.getValue() << "'";
  }
};

/// Probe the HipDpsOp shared default on a zero-result memref-mode operation.
struct TestHipDpsDefaultReifyPass final
    : public mlir::PassWrapper<TestHipDpsDefaultReifyPass,
                               mlir::OperationPass<mlir::ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TestHipDpsDefaultReifyPass)

  llvm::StringRef getArgument() const final {
    return "test-hip-dps-default-reify";
  }
  llvm::StringRef getDescription() const final {
    return "Test the shared HIP DPS default reification contract";
  }

  void runOnOperation() final {
    mlir::IRRewriter rewriter(&getContext());
    mlir::WalkResult walkResult =
        getOperation().walk([&](mlir::hip::HipDpsOp op) -> mlir::WalkResult {
          mlir::Operation *operation = op.getOperation();
          if (operation->hasAttr("test.reify_rank_zero")) {
            auto reify =
                mlir::cast<mlir::ReifyRankedShapedTypeOpInterface>(operation);
            rewriter.setInsertionPoint(operation);
            mlir::ReifiedRankedShapedTypeDims reified;
            if (mlir::failed(reify.reifyResultShapes(rewriter, reified)) ||
                reified.size() != 1 || !reified.front().empty()) {
              operation->emitOpError(
                  "rank-zero reification must return one empty shape");
              return mlir::WalkResult::interrupt();
            }
            operation->setAttr("test.rank_zero_reified",
                               rewriter.getUnitAttr());
            return mlir::WalkResult::advance();
          }

          if (operation->hasAttr("test.default_reify_failure_atomic")) {
            auto dps = mlir::cast<mlir::DestinationStyleOpInterface>(operation);
            mlir::Operation::operand_range inits = dps.getDpsInits();
            if (operation->getNumResults() < 2 || inits.size() < 2) {
              operation->emitOpError(
                  "default-reify atomicity fixture requires two results");
              return mlir::WalkResult::interrupt();
            }

            mlir::Value secondInit = *std::next(inits.begin());
            mlir::Type initType = secondInit.getType();
            auto rankedInit = mlir::cast<mlir::RankedTensorType>(initType);
            llvm::SmallVector<int64_t> invalidShape(rankedInit.getShape());
            invalidShape.push_back(mlir::ShapedType::kDynamic);
            mlir::Type invalidType = mlir::RankedTensorType::get(
                invalidShape, rankedInit.getElementType(),
                rankedInit.getEncoding());
            secondInit.setType(invalidType);

            mlir::Block *block = operation->getBlock();
            size_t before = std::distance(block->begin(), block->end());
            rewriter.setInsertionPoint(operation);
            mlir::ReifiedRankedShapedTypeDims reified;
            mlir::LogicalResult status =
                op.reifyResultShapes(rewriter, reified);
            size_t after = std::distance(block->begin(), block->end());

            secondInit.setType(initType);
            if (mlir::succeeded(status)) {
              operation->emitOpError(
                  "rank-mismatched second init unexpectedly reified");
              return mlir::WalkResult::interrupt();
            }
            if (after != before || !reified.empty()) {
              operation->emitOpError("failed default reification mutated IR");
              return mlir::WalkResult::interrupt();
            }
            operation->setAttr("test.default_reify_failure_atomic_passed",
                               rewriter.getUnitAttr());
            return mlir::WalkResult::advance();
          }

          if (!operation->hasAttr("test.default_reify"))
            return mlir::WalkResult::advance();
          rewriter.setInsertionPoint(operation);
          mlir::ReifiedRankedShapedTypeDims reified;
          if (mlir::failed(op.reifyResultShapes(rewriter, reified))) {
            operation->emitOpError(
                "shared default reification unexpectedly failed");
            return mlir::WalkResult::interrupt();
          }
          if (!reified.empty()) {
            operation->emitOpError()
                << "shared default reification returned " << reified.size()
                << " vector(s) for a zero-result memref-mode op";
            return mlir::WalkResult::interrupt();
          }
          return mlir::WalkResult::advance();
        });
    if (walkResult.wasInterrupted())
      signalPassFailure();
  }
};

struct TestGqaReifyFailureAtomicPass final
    : public mlir::PassWrapper<TestGqaReifyFailureAtomicPass,
                               mlir::OperationPass<mlir::ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TestGqaReifyFailureAtomicPass)

  llvm::StringRef getArgument() const final {
    return "test-gqa-reify-failure-atomic";
  }
  llvm::StringRef getDescription() const final {
    return "Test mutation-free failure of unsupported GQA reification";
  }

  void runOnOperation() final {
    mlir::IRRewriter rewriter(&getContext());
    mlir::WalkResult walkResult = getOperation().walk([&](mlir::hip::GqaOp op)
                                                          -> mlir::WalkResult {
      if (op->hasAttr("test.gqa_reify_supported")) {
        rewriter.setInsertionPoint(op);
        mlir::ReifiedRankedShapedTypeDims reified;
        if (mlir::failed(op.reifyResultShapes(rewriter, reified)) ||
            reified.size() != 3) {
          op.emitOpError("supported GQA reification unexpectedly failed");
          return mlir::WalkResult::interrupt();
        }
        op.emitRemark("supported GQA reification succeeded");
        return mlir::WalkResult::advance();
      }
      if (op->hasAttr("test.gqa_reify_quant_matrix")) {
        mlir::Block *block = op->getBlock();
        size_t before = std::distance(block->begin(), block->end());
        mlir::DictionaryAttr attrsBefore = op->getAttrDictionary();
        mlir::Type pastValueType = op.getPastValue().getType();
        for (llvm::StringRef kind : {"rotary_interleaved", "per_tensor", "int4",
                                     "mixed_scheme", "mixed_dtype"}) {
          injectUnsupportedGqaFeature(op, kind);
          rewriter.setInsertionPoint(op);
          mlir::ReifiedRankedShapedTypeDims reified;
          if (mlir::succeeded(op.reifyResultShapes(rewriter, reified)) ||
              static_cast<size_t>(
                  std::distance(block->begin(), block->end())) != before ||
              !reified.empty()) {
            op.emitOpError() << "unsupported GQA " << kind
                             << " reification was not mutation-free";
            return mlir::WalkResult::interrupt();
          }
          op.emitRemark() << "failed GQA " << kind
                          << " reification left IR unchanged";
          op->setAttrs(attrsBefore);
          op.getPastValue().setType(pastValueType);
        }
        return mlir::WalkResult::advance();
      }
      mlir::Attribute marker = op->getAttr("test.gqa_reify_failure_atomic");
      if (!marker)
        return mlir::WalkResult::advance();
      auto kind = mlir::dyn_cast<mlir::StringAttr>(marker);
      injectUnsupportedGqaFeature(op, kind ? kind.getValue() : "softcap");
      mlir::Block *block = op->getBlock();
      size_t before = std::distance(block->begin(), block->end());
      mlir::DictionaryAttr attrsBefore = op->getAttrDictionary();
      rewriter.setInsertionPoint(op);
      mlir::ReifiedRankedShapedTypeDims reified;
      if (mlir::succeeded(op.reifyResultShapes(rewriter, reified))) {
        op.emitOpError("unsupported GQA reification unexpectedly succeeded");
        return mlir::WalkResult::interrupt();
      }
      size_t after = std::distance(block->begin(), block->end());
      if (after != before || op->getAttrDictionary() != attrsBefore ||
          !reified.empty()) {
        op.emitOpError("failed GQA reification mutated IR");
        return mlir::WalkResult::interrupt();
      }
      op.emitRemark("failed GQA reification left IR unchanged");
      return mlir::WalkResult::advance();
    });
    if (walkResult.wasInterrupted())
      signalPassFailure();
  }
};

struct TestOneHotReifyFailureAtomicPass final
    : public mlir::PassWrapper<TestOneHotReifyFailureAtomicPass,
                               mlir::OperationPass<mlir::ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TestOneHotReifyFailureAtomicPass)

  llvm::StringRef getArgument() const final {
    return "test-one-hot-reify-failure-atomic";
  }
  llvm::StringRef getDescription() const final {
    return "Test mutation-free failure of malformed OneHot reification";
  }

  void runOnOperation() final {
    mlir::IRRewriter rewriter(&getContext());
    mlir::WalkResult walkResult =
        getOperation().walk([&](mlir::hip::OneHotOp op) -> mlir::WalkResult {
          if (!op->hasAttr("test.one_hot_reify_failure_atomic"))
            return mlir::WalkResult::advance();
          auto outputType =
              mlir::dyn_cast<mlir::RankedTensorType>(op.getOutput().getType());
          if (!outputType || op->getNumResults() != 1) {
            op.emitOpError("atomicity fixture requires one tensor result");
            return mlir::WalkResult::interrupt();
          }
          int64_t axis = op.getAxis();
          if (axis < 0)
            axis += outputType.getRank();
          if (axis < 0 || axis >= outputType.getRank() ||
              outputType.isDynamicDim(axis)) {
            op.emitOpError("atomicity fixture requires a static valid axis");
            return mlir::WalkResult::interrupt();
          }
          llvm::SmallVector<int64_t> contradictoryShape(
              outputType.getShape().begin(), outputType.getShape().end());
          ++contradictoryShape[axis];
          mlir::Type contradictoryType = outputType.clone(contradictoryShape);
          op.getOutput().setType(contradictoryType);
          op->getResult(0).setType(contradictoryType);

          mlir::Block *block = op->getBlock();
          size_t before = std::distance(block->begin(), block->end());
          mlir::DictionaryAttr attrsBefore = op->getAttrDictionary();
          mlir::Type outputTypeBefore = op.getOutput().getType();
          mlir::Type resultTypeBefore = op->getResult(0).getType();
          rewriter.setInsertionPoint(op);
          mlir::ReifiedRankedShapedTypeDims reified;
          if (mlir::succeeded(op.reifyResultShapes(rewriter, reified))) {
            op.emitOpError(
                "malformed OneHot reification unexpectedly succeeded");
            return mlir::WalkResult::interrupt();
          }
          size_t after = std::distance(block->begin(), block->end());
          if (after != before || op->getAttrDictionary() != attrsBefore ||
              op.getOutput().getType() != outputTypeBefore ||
              op->getResult(0).getType() != resultTypeBefore ||
              !reified.empty()) {
            op.emitOpError("failed OneHot reification mutated IR");
            return mlir::WalkResult::interrupt();
          }
          op.emitRemark("failed OneHot reification left IR unchanged");
          return mlir::WalkResult::advance();
        });
    if (walkResult.wasInterrupted())
      signalPassFailure();
  }
};

struct TestMakeGqaSoftcapUnsupportedPass final
    : public mlir::PassWrapper<TestMakeGqaSoftcapUnsupportedPass,
                               mlir::OperationPass<mlir::ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(
      TestMakeGqaSoftcapUnsupportedPass)

  llvm::StringRef getArgument() const final {
    return "test-make-gqa-softcap-unsupported";
  }
  llvm::StringRef getDescription() const final {
    return "Inject unsupported GQA features after input verification";
  }

  void runOnOperation() final {
    getOperation().walk([&](mlir::hip::GqaOp op) {
      if (!op->hasAttr("test.gqa_lowering_unsupported"))
        return;
      mlir::Attribute marker = op->getAttr("test.gqa_lowering_unsupported");
      auto kind = mlir::dyn_cast<mlir::StringAttr>(marker);
      injectUnsupportedGqaFeature(op, kind ? kind.getValue() : "softcap");
    });
  }
};

} // namespace

void mlir::hip::test::registerHipTestPasses(DialectRegistry &registry) {
  registry.addExtension(
      +[](MLIRContext *, HipDialect *dialect) {
        RegisteredOperationName::insert<TestMalformedReifyOp>(*dialect);
      });
  PassRegistration<TestHipDpsDefaultReifyPass>();
  PassRegistration<TestGqaReifyFailureAtomicPass>();
  PassRegistration<TestOneHotReifyFailureAtomicPass>();
  PassRegistration<TestMakeGqaSoftcapUnsupportedPass>();
}
