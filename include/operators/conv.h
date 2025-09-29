#pragma once
#include "core/operator.h"

namespace infini {
class ConvBaseObj : public OperatorObj {
  public:
    enum class PaddingMode {
        NOTSET,
        SAME_UPPER,
        SAME_LOWER,
        VALID,
    };

    static PaddingMode fromPaddingModeStr(std::string auto_pad) {
        if (auto_pad == "NOTSET") {
            return PaddingMode::NOTSET;
        } else if (auto_pad == "SAME_UPPER") {
            return PaddingMode::SAME_UPPER;
        } else if (auto_pad == "SAME_LOWER") {
            return PaddingMode::SAME_LOWER;
        } else if (auto_pad == "VALID") {
            return PaddingMode::VALID;
        } else {
            return PaddingMode::NOTSET;  // Default to NOTSET for unknown values
        }
    }

  protected:
    PaddingMode padding;
    vector<int> dilations;
    int group;
    vector<int> kernel_shape;
    vector<int> pads; 
    vector<int> strides;

    ActType act;

  public:
    ConvBaseObj(GraphObj *graph, OpType opType, 
                TensorVec inputs, Tensor &output,
                std::string auto_pad = "NOTSET", const vector<int> &dilations = {},
                int group = 1, const vector<int> &kernel_shape = {},
                const vector<int> &pads = {}, const vector<int> &strides = {},
                ActType act = ActType::None);
    
    std::string toString() const override;

    // Bias set to zeros if not provided, subclasses may override for zero_points
    int numInputs() const override { return 3; }  
    int numOutputs() const override { return 1; }

    // Getters
    PaddingMode getPaddingMode() const { return padding; }
    vector<int> getDilations() const { return dilations; }
    vector<int> getKernelShape() const { return kernel_shape; }
    vector<int> getPads() const { return pads; }
    vector<int> getStrides() const { return strides; }
    // virtual int getNumGroups() const { return group; }
    int getGroup() const { return group; }
    auto getPadStrideDilation() const { return tuple(pads, strides, dilations); }
    int getChannelPerGroup() const {
        return inputs[1]->getDims()[1];
    }
    // Bias are set zeros if not provided
    Tensor getBias() const { return inputs.size() > 2 ? inputs[2] : nullptr; }
    ActType getAct() const { return act; }

  private:
    vector<int> getWorkloadVector() const override;
    vector<int> getOpAttrVector() const override;
};

class ConvObj : public ConvBaseObj {
  public:
    ConvObj(GraphObj *graph, 
            Tensor input, Tensor weight, Tensor bias, Tensor output,
            std::string auto_pad = "NOTSET", const vector<int> &dilations = {},
            int group = 1, const vector<int> &kernel_shape = {},
            const vector<int> &pads = {}, const vector<int> &strides = {},
            ActType act = ActType::None);

    optional<vector<Shape>> inferShape(const TensorVec &inputs) override;
    OP_CLONE(ConvObj);
};

class ConvIntegerObj : public ConvBaseObj {
  private:
    Tensor x_zero_point;
    Tensor w_zero_point;

  public:
    ConvIntegerObj(GraphObj *graph, 
                   Tensor input, Tensor weight, Tensor output,
                   Tensor x_zero_point = nullptr, Tensor w_zero_point = nullptr,
                   std::string auto_pad = "NOTSET", const vector<int> &dilations = {},
                   int group = 1, const vector<int> &kernel_shape = {},
                   const vector<int> &pads = {}, const vector<int> &strides = {});
    OP_CLONE(ConvIntegerObj);

    optional<vector<Shape>> inferShape(const TensorVec &inputs) override;
    int numInputs() const override {
        int count = 2;  // input, weight
        if (x_zero_point) count++;
        if (w_zero_point) count++;
        return count;
    }
};

class ConvTransposeObj : public ConvBaseObj {
  private:
    vector<int> output_padding;
    vector<int> output_shape;

  public:
    ConvTransposeObj(GraphObj *graph, Tensor input, Tensor weight, Tensor output,
                     std::string auto_pad = "NOTSET", const vector<int> &dilations = {1, 1},
                     int group = 1, const vector<int> &pads = {}, const vector<int> &strides = {1, 1},
                     const vector<int> &output_padding = {}, const vector<int> &output_shape = {},
                     Tensor bias = nullptr, ActType act = ActType::None);
    OP_CLONE(ConvTransposeObj);

    optional<vector<Shape>> inferShape(const TensorVec &inputs) override;
    int numInputs() const override { return getBias() ? 3 : 2; }
    std::pair<int, int> getOutputPadding() const { return {output_padding[0], output_padding[1]}; }
    vector<int> getOutputShape() const { return output_shape; }
};

class ConvBackwardFilterObj : public ConvBaseObj {
  public:
    ConvBackwardFilterObj(GraphObj *graph, Tensor inputX, Tensor diffY, Tensor diffW,
                          PaddingMode padding = PaddingMode::NOTSET, const vector<int> &dilations = {1, 1},
                          int group = 1, const vector<int> &pads = {}, const vector<int> &strides = {1, 1},
                          Tensor bias = nullptr, ActType act = ActType::None);
    OP_CLONE(ConvBackwardFilterObj);

    optional<vector<Shape>> inferShape(const TensorVec &inputs) override;
};
} // namespace infini
