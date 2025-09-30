#include "operators/conv.h"

namespace infini {
ConvBaseObj::ConvBaseObj(GraphObj *graph, OpType opType, TensorVec inputs, Tensor &output,
                         std::string auto_pad, const vector<int> &dilations_,
                         int group_, const vector<int> &kernel_shape_,
                         const vector<int> &pads_, const vector<int> &strides_,
                         ActType act_)
    : OperatorObj(opType, inputs, {output}),
                  padding(fromPaddingModeStr(auto_pad)),
                  group(group_), act(act_),
                  dilations(dilations_), kernel_shape(kernel_shape_),
                  pads(pads_), strides(strides_) 
{
    setAuxilaryAttributes();
    IT_ASSERT(checkValid(graph));
}

std::string ConvBaseObj::toString() const {
    std::ostringstream os;
    os << type.toString() << "[" << getGuid() << "]" << "(";

    for (size_t i = 0; i < inputs.size(); ++i) {
        os << "input" << i << "=" << vecToString(inputs[i]->getDims());
        if (i < inputs.size() - 1) os << ",";
    }

    os << ", auto_pad=";
    switch(padding) {
        case PaddingMode::NOTSET: os << "NOTSET"; break;
        case PaddingMode::SAME_UPPER: os << "SAME_UPPER"; break;
        case PaddingMode::SAME_LOWER: os << "SAME_LOWER"; break;
        case PaddingMode::VALID: os << "VALID"; break;
    }

    os << ", dilations=" << vecToString(dilations);
    os << ", group=" << group;
    os << ", kernel_shape=" << vecToString(kernel_shape);
    os << ", pads=" << vecToString(pads);
    os << ", strides=" << vecToString(strides);
    os << ", act=" << enum_to_underlying(act);

    os << ", input_guids=[";
    for (size_t i = 0; i < inputs.size(); ++i) {
        os << inputs[i]->getGuid();
        if (i < inputs.size() - 1) os << ",";
    }
    os << "], output_guid=" << outputs[0]->getGuid();

    os << ")";
    return os.str();
}

void ConvBaseObj::setAuxilaryAttributes() {
    int ndim;

    // kernel_shape
    if (kernel_shape.empty()) {
        IT_ASSERT(inputs.size() >= 2, "Weight tensor missing for kernel_shape inference");
        kernel_shape.assign(inputs[1]->getDims().begin() + 2, inputs[1]->getDims().end());
    }
    ndim = static_cast<int>(kernel_shape.size());

    // strides
    if (strides.empty()) strides.assign(ndim, 1);
    else IT_ASSERT(static_cast<int>(strides.size()) == ndim, "strides size mismatch");

    // dilations
    if (dilations.empty()) dilations.assign(ndim, 1);
    else IT_ASSERT(static_cast<int>(dilations.size()) == ndim, "dilations size mismatch");

    // paddings
    if (padding != PaddingMode::NOTSET) {
        IT_ASSERT(pads.empty(), "pads cannot be used with auto_pad");
    }

    if (pads.empty()) {
        pads.resize(ndim * 2, 0);
        if (padding == PaddingMode::SAME_UPPER || padding == PaddingMode::SAME_LOWER) {
            const auto &X_dims = inputs[0]->getDims();
            for (int i = 0; i < ndim; ++i) {
                int input_size = X_dims[i + 2];
                int k = kernel_shape[i];
                int s = strides[i];
                int d = dilations[i];
                int effective_k = (k - 1) * d + 1;
                int out_size = (input_size + s - 1) / s; // ceil division
                int total_pad = std::max(0, (out_size - 1) * s + effective_k - input_size);
                int pad_begin = (padding == PaddingMode::SAME_UPPER) ? total_pad / 2 : (total_pad + 1) / 2;
                int pad_end = total_pad - pad_begin;
                pads[i] = pad_begin;
                pads[i + ndim] = pad_end;
            }
        }
    } else {
        IT_ASSERT(static_cast<int>(pads.size()) == ndim * 2, "pads size mismatch");
    }
}

ConvObj::ConvObj(GraphObj *graph, Tensor input, Tensor weight, Tensor bias, Tensor output,
                 std::string auto_pad, const vector<int> &dilations,
                 int group, const vector<int> &kernel_shape,
                 const vector<int> &pads, const vector<int> &strides,
                 ActType act)
    : ConvBaseObj(graph, OpType::Conv, TensorVec{input, weight, bias},
                  output, auto_pad, dilations, group,
                  kernel_shape.empty() ? vector<int>(weight->getDims().begin() + 2, weight->getDims().end())
                                       : kernel_shape,
                  pads, strides, act) {}

optional<vector<Shape>> ConvObj::inferShape(const TensorVec &inputs) {
    // Implement ONNX Conv shape inference
    // Simplified version
    const auto &input = inputs[0];
    const auto &weight = inputs[1];
    auto input_dims = input->getDims();
    auto weight_dims = weight->getDims();
    int ndim = input_dims.size() - 2; // spatial dims
    vector<int> output_dims(ndim + 2);
    output_dims[0] = input_dims[0]; // N
    output_dims[1] = weight_dims[0]; // C_out
    for (size_t i = 0; i < static_cast<size_t>(ndim); ++i) {
        int input_size = input_dims[i + 2];
        int kernel_size = kernel_shape[i];
        int pad = i < pads.size() ? pads[i] : 0;
        int stride = i < strides.size() ? strides[i] : 1;
        int dilation = i < dilations.size() ? dilations[i] : 1;
        int output_size = (input_size + 2 * pad - dilation * (kernel_size - 1) - 1) / stride + 1;
        output_dims[i + 2] = output_size;
    }
    return {{{output_dims}}};
}

ConvTransposeObj::ConvTransposeObj(GraphObj *graph, Tensor input, Tensor weight, Tensor bias, Tensor output,
                                   std::string auto_pad, const vector<int> &dilations,
                                   int group, const vector<int> &pads, const vector<int> &strides,
                                   const vector<int> &output_padding, const vector<int> &output_shape,
                                   ActType act)
    : ConvBaseObj(graph, OpType::ConvTranspose, TensorVec{input, weight, bias},
                  output, auto_pad, dilations, group,
                  vector<int>(weight->getDims().begin() + 2, weight->getDims().end()),
                  pads, strides, act),
      output_padding(output_padding), output_shape(output_shape) {}

optional<vector<Shape>> ConvTransposeObj::inferShape(const TensorVec &inputs) {
    // Implement ONNX ConvTranspose shape inference
    // Simplified version
    const auto &input = inputs[0];
    const auto &weight = inputs[1];
    auto input_dims = input->getDims();
    auto weight_dims = weight->getDims();
    int ndim = input_dims.size() - 2;
    vector<int> output_dims(ndim + 2);
    output_dims[0] = input_dims[0];
    output_dims[1] = weight_dims[1] * group;
    for (size_t i = 0; i < static_cast<size_t>(ndim); ++i) {
        int input_size = input_dims[i + 2];
        int kernel_size = kernel_shape[i];
        int pad = i < pads.size() ? pads[i] : 0;
        int stride = i < strides.size() ? strides[i] : 1;
        int dilation = i < dilations.size() ? dilations[i] : 1;
        int output_pad = i < output_padding.size() ? output_padding[i] : 0;
        int output_size = (input_size - 1) * stride - 2 * pad + dilation * (kernel_size - 1) + output_pad + 1;
        output_dims[i + 2] = output_size;
    }
    return {{{output_dims}}};
}

// ConvIntegerObj::ConvIntegerObj(GraphObj *graph, Tensor input, Tensor weight, Tensor bias, Tensor output,
//                                Tensor x_zero_point, Tensor w_zero_point,
//                                std::string auto_pad, const vector<int> &dilations,
//                                int group, const vector<int> &kernel_shape,
//                                const vector<int> &pads, const vector<int> &strides,
//                                ActType act)
//     : ConvBaseObj(graph, OpType::ConvInteger, TensorVec{input, weight, bias, x_zero_point, w_zero_point},
//                   output, auto_pad, dilations, group,
//                   kernel_shape.empty() ? vector<int>(weight->getDims().begin() + 2, weight->getDims().end())
//                                        : kernel_shape,
//                   pads, strides, act),
//       x_zero_point(x_zero_point), w_zero_point(w_zero_point) {}

// optional<vector<Shape>> ConvIntegerObj::inferShape(const TensorVec &inputs) {
//     // Similar to ConvObj but for integer
//     const auto &input = inputs[0];
//     const auto &weight = inputs[1];
//     auto input_dims = input->getDims();
//     auto weight_dims = weight->getDims();
//     int ndim = input_dims.size() - 2;
//     vector<int> output_dims(ndim + 2);
//     output_dims[0] = input_dims[0];
//     output_dims[1] = weight_dims[0];
//     for (size_t i = 0; i < static_cast<size_t>(ndim); ++i) {
//         int input_size = input_dims[i + 2];
//         int kernel_size = kernel_shape[i];
//         int pad = i < pads.size() ? pads[i] : 0;
//         int stride = i < strides.size() ? strides[i] : 1;
//         int dilation = i < dilations.size() ? dilations[i] : 1;
//         int output_size = (input_size + 2 * pad - dilation * (kernel_size - 1) - 1) / stride + 1;
//         output_dims[i + 2] = output_size;
//     }
//     return {{{output_dims}}};
// }


ConvBackwardFilterObj::ConvBackwardFilterObj(GraphObj *graph, Tensor inputX, Tensor diffY, Tensor bias, Tensor diffW,
                                             std::string auto_pad, const vector<int> &dilations,
                                             int group, const vector<int> &pads, const vector<int> &strides,
                                            ActType act)
    : ConvBaseObj(graph, OpType::ConvBackwardFilter, TensorVec{inputX, diffY, bias}, diffW,
                  auto_pad, dilations, group, vector<int>(diffW->getDims().begin() + 2, diffW->getDims().end()), pads, strides, act) {}

optional<vector<Shape>> ConvBackwardFilterObj::inferShape(const TensorVec &inputs) {
    // Infer shape for diffW
    const auto &inputX = inputs[0];
    const auto &diffY = inputs[1];
    auto input_dims = inputX->getDims();
    auto diffY_dims = diffY->getDims();
    vector<int> weight_dims;
    weight_dims.push_back(diffY_dims[1]); // C_out
    weight_dims.push_back(input_dims[1] / group); // C_in / group
    for (size_t i = 0; i < kernel_shape.size(); ++i) {
        weight_dims.push_back(kernel_shape[i]);
    }
    return {{{weight_dims}}};
}

vector<int> ConvBaseObj::getWorkloadVector() const {
    vector<int> result;
    result.insert(result.end(), type.underlying());
    result.insert(result.end(), inputs[0]->getDims().begin(), inputs[0]->getDims().end());
    result.insert(result.end(), inputs[1]->getDims().begin(), inputs[1]->getDims().end());
    result.insert(result.end(), inputs[2]->getDims().begin(), inputs[2]->getDims().end());
    result.insert(result.end(), outputs[0]->getDims().begin(), outputs[0]->getDims().end());
    result.insert(result.end(), outputs[1]->getDims().begin(), outputs[1]->getDims().end());

    result.insert(result.end(), static_cast<int>(padding));
    result.insert(result.end(), dilations.begin(), dilations.end());
    result.insert(result.end(), group);
    result.insert(result.end(), kernel_shape.begin(), kernel_shape.end());
    result.insert(result.end(), pads.begin(), pads.end());
    result.insert(result.end(), strides.begin(), strides.end());
    return result;
}
vector<int> ConvBaseObj::getOpAttrVector() const {
    vector<int> result;
    result.insert(result.end(), type.underlying());
    result.insert(result.end(), pads.begin(), pads.end());
    result.insert(result.end(), strides.begin(), strides.end());
    result.insert(result.end(), dilations.begin(), dilations.end());
    return result;
}

} // namespace infini
