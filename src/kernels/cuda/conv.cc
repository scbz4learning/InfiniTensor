#include "operators/conv.h"
#include "core/kernel.h"
#include "cuda/cuda_runtime.h"
#include "cuda/cuda_utility.h"
#include <chrono>
#include <functional>
#include <limits>
#include <tuple>

namespace infini {

struct ConvCuDnnPerfRecordObj : public PerfRecordObj {
    int algo = 0; // cudnnConvolutionFwdAlgo_t
    int mode = 1;
    size_t workspaceSize = 100000;
    bool fuseAct = false;

    void to_json(json &j) override {
        j["type"] = 1;
        j["data"] = std::make_tuple(algo, mode, fuseAct, time, workspaceSize);
    }

    static PerfRecord from_json(const json &j) {
        ConvCuDnnPerfRecordObj tmp;
        auto [Algo, Mode, FuseAct, Time, WorkspaceSize] =
            j["data"].get<tuple<int, int, bool, double, size_t>>();
        tmp.algo = Algo;
        tmp.mode = Mode;
        tmp.fuseAct = FuseAct;
        tmp.time = Time;
        tmp.workspaceSize = WorkspaceSize;
        return make_ref<ConvCuDnnPerfRecordObj>(tmp);
    }
};

using ConvCuDnnPerfRecord = Ref<ConvCuDnnPerfRecordObj>;

class convCudnn : public Kernel {

    static constexpr int N_ALGO = 8;
    static constexpr int N_MODE = 2;
    static constexpr cudnnConvolutionFwdAlgo_t ALGOS[8] = {
        CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM,
        CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM,
        CUDNN_CONVOLUTION_FWD_ALGO_GEMM,
        CUDNN_CONVOLUTION_FWD_ALGO_DIRECT,
        CUDNN_CONVOLUTION_FWD_ALGO_FFT,
        CUDNN_CONVOLUTION_FWD_ALGO_FFT_TILING,
        CUDNN_CONVOLUTION_FWD_ALGO_WINOGRAD,
        CUDNN_CONVOLUTION_FWD_ALGO_WINOGRAD_NONFUSED
    };

    static constexpr cudnnConvolutionMode_t MODES[2] = {
        CUDNN_CONVOLUTION, CUDNN_CROSS_CORRELATION
    };

    std::tuple<void*, void*, void*, cudnnTensorDescriptor_t, cudnnFilterDescriptor_t,
               cudnnTensorDescriptor_t, cudnnConvolutionDescriptor_t,
               cudnnActivationDescriptor_t, cudnnTensorDescriptor_t>
    createCuDNNDescriptor(const Ref<ConvObj> &op,
                          const ConvCuDnnPerfRecord &record) const {
        // 获取输入、权重、输出
        const auto &input = op->getInputs(0);
        const auto &weight = op->getInputs(1);
        void* inData = input->getRawDataPtr<void*>();
        void* knData = weight->getRawDataPtr<void*>();
        void* outData = op->getOutput()->getRawDataPtr<void*>();

        // bias 可选
        void* biasData = nullptr;
        cudnnTensorDescriptor_t biasDesc = nullptr;
        if (op->getInputs().size() > 2 && op->getBias() != nullptr && !op->getBias()->isNull()) {
            biasData = op->getBias()->getRawDataPtr<void*>();
            checkCudnnError(cudnnCreateTensorDescriptor(&biasDesc));
            int M = op->M();
            int ndim = static_cast<int>(input->getDims().size() - 2); // 空间维度
            std::vector<int> dims(ndim + 2, 1);
            dims[0] = 1; // batch
            dims[1] = M; // channels
            std::vector<int> strides(ndim + 2, 1);
            checkCudnnError(cudnnSetTensorNdDescriptor(
                biasDesc, cudnnDataTypeConvert(input->getDType()),
                dims.size(), dims.data(), strides.data()
            ));
        }

        // input descriptor
        cudnnTensorDescriptor_t inDesc;
        checkCudnnError(cudnnCreateTensorDescriptor(&inDesc));
        auto inputDims = input->getDims();
        std::vector<int> inStrides(inputDims.size(), 1); // contiguous
        checkCudnnError(cudnnSetTensorNdDescriptor(
            inDesc, cudnnDataTypeConvert(input->getDType()),
            inputDims.size(), inputDims.data(), inStrides.data()
        ));

        // weight descriptor
        cudnnFilterDescriptor_t knDesc;
        checkCudnnError(cudnnCreateFilterDescriptor(&knDesc));
        auto weightDims = weight->getDims();
        checkCudnnError(cudnnSetFilterNdDescriptor(
            knDesc, cudnnDataTypeConvert(weight->getDType()),
            CUDNN_TENSOR_NCHW, weightDims.size(), weightDims.data()
        ));

        // convolution descriptor
        cudnnConvolutionDescriptor_t convDesc;
        checkCudnnError(cudnnCreateConvolutionDescriptor(&convDesc));
        auto [pads, strides, dilations] = op->getPadStrideDilation();
        int ndim = static_cast<int>(pads.size() / 2);
        std::vector<int> padVec(pads.begin(), pads.begin() + ndim);
        std::vector<int> strideVec(strides.begin(), strides.begin() + ndim);
        std::vector<int> dilationVec(dilations.begin(), dilations.begin() + ndim);
        checkCudnnError(cudnnSetConvolutionNdDescriptor(
            convDesc, ndim, padVec.data(), strideVec.data(), dilationVec.data(),
            MODES[record->mode], cudnnDataTypeConvert(input->getDType())
        ));
        if (op->getGroup() > 1) {
            checkCudnnError(cudnnSetConvolutionGroupCount(convDesc, op->getGroup()));
        }

        // activation descriptor (不激活)
        cudnnActivationDescriptor_t actDesc;
        checkCudnnError(cudnnCreateActivationDescriptor(&actDesc));
        checkCudnnError(cudnnSetActivationDescriptor(
            actDesc, CUDNN_ACTIVATION_IDENTITY, CUDNN_NOT_PROPAGATE_NAN, 0
        ));

        // cudnnGetConvolutionNdForwardOutputDim 废弃了
        // output descriptor（直接用 OP/inferShape 的输出 shape）
        cudnnTensorDescriptor_t outDesc;
        checkCudnnError(cudnnCreateTensorDescriptor(&outDesc));
        auto opOutDims = op->getOutput()->getDims();
        std::vector<int> outStrides(opOutDims.size(), 1); // 默认连续内存，无需手动计算
        checkCudnnError(cudnnSetTensorNdDescriptor(
            outDesc, cudnnDataTypeConvert(input->getDType()),
            opOutDims.size(), opOutDims.data(), outStrides.data()
        ));

        return std::make_tuple(inData, knData, outData, inDesc, knDesc,
                               biasDesc, convDesc, actDesc, outDesc);
    }

    bool cuDNNUnfused(const Ref<ConvObj> &op, const ConvCuDnnPerfRecord &record,
                      const CudaRuntimeObj *context) const {
        cudnnStatus_t stat;

        const auto &[inData, knData, outData, inDesc, knDesc, biasDesc,
                     convDesc, actDesc, outDesc] = createCuDNNDescriptor(op, record);

        size_t wsSize = record->workspaceSize;
        CudaPtr wsData = context->getWorkspace(wsSize);
        float alpha = 1.f, beta = 0.f;

        Tensor bias = op->getBias();
        void* biasData = (bias && !bias->isNull()) ? bias->getRawDataPtr<void*>() : nullptr;

        if (biasData) {
            stat = cudnnConvolutionBiasForward(
                context->cudnnHandle(), &alpha,
                inDesc, inData,
                knDesc, knData,
                convDesc,
                ALGOS[record->algo],
                wsData, wsSize,
                &beta,
                outDesc, outData,
                biasDesc, biasData
            );
        } else {
            stat = cudnnConvolutionForward(
                context->cudnnHandle(), &alpha,
                inDesc, inData,
                knDesc, knData,
                convDesc,
                ALGOS[record->algo],
                wsData, wsSize,
                &beta,
                outDesc, outData
            );
        }

        if (stat != CUDNN_STATUS_SUCCESS) return false;

        checkCudnnError(cudnnDestroyTensorDescriptor(outDesc));
        checkCudnnError(cudnnDestroyActivationDescriptor(actDesc));
        checkCudnnError(cudnnDestroyConvolutionDescriptor(convDesc));
        if (biasDesc) checkCudnnError(cudnnDestroyTensorDescriptor(biasDesc));
        checkCudnnError(cudnnDestroyFilterDescriptor(knDesc));
        checkCudnnError(cudnnDestroyTensorDescriptor(inDesc));

        return true;
    }

    // compute / tune 与之前保持一致
    void compute(const Operator &op, const RuntimeObj *context) const override {
        auto record = make_ref<ConvCuDnnPerfRecordObj>();
        compute(op, record, context);
    }

    PerfRecord tune(const Operator &_op, const RuntimeObj *_context) const override {
        ConvCuDnnPerfRecordObj ret;
        ret.time = std::numeric_limits<double>::max();
        auto context = dynamic_cast<const CudaRuntimeObj *>(_context);
        auto op = as<ConvObj>(_op);

        for (int mode = 1; mode < 2; mode++) { // only cross-correlation
            for (int algo = 0; algo < N_ALGO; algo++) {
                auto recordRef = make_ref<ConvCuDnnPerfRecordObj>();
                auto &record = *recordRef;
                record.mode = mode;
                record.algo = algo;
                cudnnStatus_t stat;

                const auto &[inData, knData, outData, inDesc, knDesc, biasDesc,
                             convDesc, actDesc, outDesc] = createCuDNNDescriptor(op, recordRef);

                stat = cudnnGetConvolutionForwardWorkspaceSize(
                    context->cudnnHandle(), inDesc, knDesc, convDesc, outDesc,
                    ALGOS[record.algo], &record.workspaceSize
                );
                if (stat != CUDNN_STATUS_SUCCESS) continue;
                if (record.workspaceSize > context->getWorkspaceSize()) continue;

                CudaPtr wsData = context->getWorkspace(record.workspaceSize);
                float alpha = 1.f, beta = 0.f;

                stat = cudnnConvolutionForward(
                    context->cudnnHandle(), &alpha,
                    inDesc, inData, knDesc, knData,
                    convDesc, ALGOS[record.algo],
                    wsData, record.workspaceSize,
                    &beta, outDesc, outData
                );
                if (stat != CUDNN_STATUS_SUCCESS) continue;

                record.time = timeit(
                    [&]() {
                        cudnnConvolutionForward(
                            context->cudnnHandle(), &alpha,
                            inDesc, inData, knDesc, knData,
                            convDesc, ALGOS[record.algo],
                            wsData, record.workspaceSize,
                            &beta, outDesc, outData
                        );
                    },
                    [&]() { context->sync(); }
                );

                if (ret.time > record.time) ret = record;

                checkCudnnError(cudnnDestroyTensorDescriptor(outDesc));
                checkCudnnError(cudnnDestroyActivationDescriptor(actDesc));
                checkCudnnError(cudnnDestroyConvolutionDescriptor(convDesc));
                if (biasDesc) checkCudnnError(cudnnDestroyTensorDescriptor(biasDesc));
                checkCudnnError(cudnnDestroyFilterDescriptor(knDesc));
                checkCudnnError(cudnnDestroyTensorDescriptor(inDesc));
            }
        }

        IT_ASSERT(ret.time < std::numeric_limits<double>::max(), "No valid algorithm found");
        return make_ref<ConvCuDnnPerfRecordObj>(ret);
    }

    void compute(const Operator &_op, const PerfRecord &_record,
                 const RuntimeObj *_context) const override {
        auto op = as<ConvObj>(_op);
        auto record = as<ConvCuDnnPerfRecordObj>(_record);
        auto context = dynamic_cast<const CudaRuntimeObj *>(_context);
        bool success = cuDNNUnfused(op, record, context);
        IT_ASSERT(success);
    }

  public:
    convCudnn() {
        auto computePtr = [this](const Operator &op, const PerfRecord &record,
                                 const RuntimeObj *context) {
            this->compute(op, record, context);
        };
        funcVec.emplace_back(computePtr);
    }
};

REGISTER_KERNEL(Device::CUDA, OpType::Conv, convCudnn, "Conv_cuDNN_CUDA");
REGISTER_CONSTRUCTOR(1, ConvCuDnnPerfRecordObj::from_json);

} // namespace infini
