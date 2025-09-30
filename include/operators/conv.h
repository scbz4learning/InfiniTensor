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
    // attributes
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
                std::string auto_pad, const vector<int> &dilations_,
                int group_, const vector<int> &kernel_shape_,
                const vector<int> &pads_, const vector<int> &strides_,
                ActType act = ActType::None);
    
    std::string toString() const override;
\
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

    int N() const { return inputs[0]->getDims()[0]; }
    int C() const { return inputs[0]->getDims()[1]; }
    std::vector<int> spatialDims() const {
        return std::vector<int>(inputs[0]->getDims().begin() + 2, 
                                inputs[0]->getDims().end());
    }
    std::vector<int> kernelSpatialDims() const {
        return std::vector<int>(inputs[1]->getDims().begin() + 2, 
                                inputs[1]->getDims().end());
    }
    int M() const { return inputs[1]->getDims()[0]; }
    int getChannelPerGroup() const {
        return inputs[1]->getDims()[1];
    }
    
    auto getPadStrideDilation() const { return tuple(pads, strides, dilations); }

    Tensor getBias() const { return inputs[2]; }
    ActType getAct() const { return act; }

  private:
    virtual void setAuxilaryAttributes();
    vector<int> getWorkloadVector() const override;
    vector<int> getOpAttrVector() const override;
};

class ConvObj : public ConvBaseObj {
  public:
    ConvObj(GraphObj *graph, 
            Tensor input, Tensor weight, Tensor bias, Tensor output,
            std::string auto_pad, const vector<int> &dilations_,
            int group_, const vector<int> &kernel_shape_,
            const vector<int> &pads_, const vector<int> &strides_,
            ActType act = ActType::None);

    optional<vector<Shape>> inferShape(const TensorVec &inputs) override;
    OP_CLONE(ConvObj);
};

// class ConvIntegerObj : public ConvBaseObj {
//   private:
//     Tensor x_zero_point;
//     Tensor w_zero_point;

//   public:
//     ConvIntegerObj(GraphObj *graph, 
//                    Tensor input, Tensor weight, Tensor bias, Tensor output,
//                    Tensor x_zero_point, Tensor w_zero_point,
//                    std::string auto_pad, const vector<int> &dilations_,
//                    int group_, const vector<int> &kernel_shape_,
//                    const vector<int> &pads_, const vector<int> &strides_,
//                    ActType act = ActType::None);
//     OP_CLONE(ConvIntegerObj);

//     optional<vector<Shape>> inferShape(const TensorVec &inputs) override;
//     int numInputs() const override { return 5; }
// };

class ConvTransposeObj : public ConvBaseObj {
  private:
    vector<int> output_padding;
    vector<int> output_shape;

  public:
    ConvTransposeObj(GraphObj *graph, Tensor input, Tensor weight, Tensor bias, Tensor output,
                     std::string auto_pad, const vector<int> &dilations_,
                     int group_, const vector<int> &pads_, const vector<int> &strides_,
                     const vector<int> &output_padding_, const vector<int> &output_shape_,
                     ActType act = ActType::None);
    OP_CLONE(ConvTransposeObj);

    optional<vector<Shape>> inferShape(const TensorVec &inputs) override;

    vector<int> getOutputPadding() const { return output_padding; }
};

class ConvBackwardFilterObj : public ConvBaseObj {
  public:
    ConvBackwardFilterObj(GraphObj *graph, Tensor inputX, Tensor diffY, Tensor bias, Tensor diffW,
                          std::string auto_pad, const vector<int> &dilations_,
                          int group, const vector<int> &pads_, const vector<int> &strides_,
                          ActType act = ActType::None);
    OP_CLONE(ConvBackwardFilterObj);

    optional<vector<Shape>> inferShape(const TensorVec &inputs) override;
};
} // namespace infini
