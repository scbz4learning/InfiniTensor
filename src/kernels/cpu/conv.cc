#include "operators/conv.h"
#include "core/kernel.h"

namespace infini {

class NaiveConv : public CpuKernelWithoutConfig {
    template <typename T>
    void doCompute(const Operator &_op, const RuntimeObj *context) const {
        auto op = as<ConvObj>(_op);
        T *iptr = op->getInputs(0)->getRawDataPtr<T *>();
        T *wptr = op->getInputs(1)->getRawDataPtr<T *>();
        T *optr = op->getOutput()->getRawDataPtr<T *>();
        vector<int> pads = op->getPads();
        vector<int> strides = op->getStrides();
        vector<int> dilations = op->getDilations();
        int g = op->getGroup();
        int cpg = op->getChannelPerGroup();
        auto inputDims = op->getInputs(0)->getDims();
        auto weightDims = op->getInputs(1)->getDims();
        auto outDims = op->getOutput()->getDims();
        int n = inputDims[0];
        int c = inputDims[1];
        int f = weightDims[0];
        int ndim = inputDims.size() - 2;
        IT_ASSERT(c % g == 0, "Input channels must be divisible by groups");
        IT_ASSERT(f % g == 0, "Output channels must be divisible by groups");
        bool need_dilate = false;
        for (int d : dilations) {
            if (d > 1) need_dilate = true;
        }
        vector<T> dilated_w;
        if (need_dilate) {
            vector<int> new_weight_spatial = weight_spatial;
            for (int i = 0; i < ndim; ++i) {
                new_weight_spatial[i] = weight_spatial[i] + (weight_spatial[i] - 1) * (dilations[i] - 1);
            }
            size_t dilated_size = static_cast<size_t>(f) * cpg;
            for (int s : new_weight_spatial) {
                dilated_size *= s;
            }
            dilated_w.resize(dilated_size, 0);
            auto copy_kernel = [&](auto&& self, int dim, size_t src_offset, size_t dst_offset) -> void {
                if (dim == ndim) {
                    dilated_w[dst_offset] = wptr[src_offset];
                    return;
                }
                for (int k = 0; k < weight_spatial[dim]; ++k) {
                    self(self, dim + 1, src_offset * weight_spatial[dim] + k, dst_offset * new_weight_spatial[dim] + k * dilations[dim]);
                }
            };
            for (int ff = 0; ff < f; ++ff) {
                for (int cc = 0; cc < cpg; ++cc) {
                    size_t src_base = static_cast<size_t>(ff) * cpg + cc;
                    size_t dst_base = static_cast<size_t>(ff) * cpg + cc;
                    copy_kernel(copy_kernel, 0, src_base, dst_base);
                }
            }
            wptr = dilated_w.data();
            weight_spatial = new_weight_spatial;
            dilations.assign(ndim, 1);
        }
        vector<int> input_spatial(inputDims.begin() + 2, inputDims.end());
        vector<int> weight_spatial(weightDims.begin() + 2, weightDims.end());
        vector<int> output_spatial(outDims.begin() + 2, outDims.end());

        auto bias = op->getBias();
        T *bptr = nullptr;
        if (bias) {
            bptr = bias->getRawDataPtr<T *>();
        }

        auto compute_for_output = [&](const vector<int>& out_pos, int cc, T& val) {
            auto loop_weight = [&](auto&& self, int dim, vector<int> w_pos) -> void {
                if (dim == ndim) {
                    vector<int> i_pos(ndim);
                    bool valid = true;
                    for (int d = 0; d < ndim; ++d) {
                        i_pos[d] = out_pos[d] * strides[d] + w_pos[d] * dilations[d] - pads[d];
                        if (i_pos[d] < 0 || i_pos[d] >= input_spatial[d]) {
                            valid = false;
                            break;
                        }
                    }
                    if (!valid) return;
                    size_t i_offset = static_cast<size_t>(nn) * c + (cc + gidx * cpg);
                    for (int d = 0; d < ndim; ++d) {
                        i_offset = i_offset * input_spatial[d] + i_pos[d];
                    }
                    size_t w_offset = static_cast<size_t>(ff) * cpg + cc;
                    for (int d = 0; d < ndim; ++d) {
                        w_offset = w_offset * weight_spatial[d] + w_pos[d];
                    }
                    val += iptr[i_offset] * wptr[w_offset];
                    return;
                }
                for (int k = 0; k < weight_spatial[dim]; ++k) {
                    vector<int> new_w_pos = w_pos;
                    new_w_pos[dim] = k;
                    self(self, dim + 1, new_w_pos);
                }
            };
            vector<int> w_pos(ndim, 0);
            loop_weight(loop_weight, 0, w_pos);
        };

        auto loop_output = [&](auto&& self, int dim, vector<int> out_pos, auto&& func) -> void {
            if (dim == ndim) {
                func(out_pos);
                return;
            }
            for (int k = 0; k < output_spatial[dim]; ++k) {
                vector<int> new_out_pos = out_pos;
                new_out_pos[dim] = k;
                self(self, dim + 1, new_out_pos, func);
            }
        };

        for (int nn = 0; nn < n; nn++) {
#pragma omp parallel for
            for (int ff = 0; ff < f; ff++) {
                int gidx = ff / (f / g);
                vector<int> out_pos(ndim, 0);
                loop_output(loop_output, 0, out_pos, [&](const vector<int>& pos) {
                    T val = 0;
                    for (int cc = 0; cc < cpg; cc++) {
                        compute_for_output(pos, cc, val);
                    }
                    size_t o_offset = static_cast<size_t>(nn) * f + ff;
                    for (int d = 0; d < ndim; ++d) {
                        o_offset = o_offset * output_spatial[d] + pos[d];
                    }
                    optr[o_offset] = val + (bptr ? bptr[ff] : 0);
                });
            }
        }
    }

    void compute(const Operator &_op,
                 const RuntimeObj *context) const override {
#define CASE(N)                                                                \
    case N:                                                                    \
        doCompute<DT<N>::t>(_op, context)

        int dataTypeIdx = _op->getDType().getIndex();
        switch (dataTypeIdx) {
            CASE(1); // DataType::Float32
            break;
            CASE(12); // DataType::UInt32
            break;
        default:
            IT_TODO_HALT();
        }
    }
};

REGISTER_KERNEL(Device::CPU, OpType::Conv, NaiveConv, "ConvNaive_CPU");

} // namespace infini
