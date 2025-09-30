#include "core/kernel.h"
#include "cuda/cuda_runtime.h"
#include "operators/conv.h"
#include <chrono>
#include <functional>
#include <limits>
#include <tuple>
namespace infini {

struct ConvTransposedCuDnnPerfRecordObj : public PerfRecordObj {
    int algo = 0; // cudnnConvolutionBwdDataAlgo_t
    int mode = 1;
    size_t workspaceSize = 100000;
    bool fuseAct = false;
};
using ConvTransposedCuDnnPerfRecord = Ref<ConvTransposedCuDnnPerfRecordObj>;

static constexpr int N_ALGO = 6;
static_assert(N_ALGO == int(CUDNN_CONVOLUTION_BWD_DATA_ALGO_COUNT),
              "Unsupported cuDNN version");
static const cudnnConvolutionBwdDataAlgo_t ALGOS[N_ALGO] = {
    CUDNN_CONVOLUTION_BWD_DATA_ALGO_0, /* non-deterministic */
    CUDNN_CONVOLUTION_BWD_DATA_ALGO_1,
    CUDNN_CONVOLUTION_BWD_DATA_ALGO_FFT,
    CUDNN_CONVOLUTION_BWD_DATA_ALGO_FFT_TILING,
    CUDNN_CONVOLUTION_BWD_DATA_ALGO_WINOGRAD,
    CUDNN_CONVOLUTION_BWD_DATA_ALGO_WINOGRAD_NONFUSED};
static const char algo_name[N_ALGO][50] = {
    // only first two can be used for NHWC format
    "CUDNN_CONVOLUTION_BWD_DATA_ALGO_0", /* non-deterministic */
    "CUDNN_CONVOLUTION_BWD_DATA_ALGO_1",
    "CUDNN_CONVOLUTION_BWD_DATA_ALGO_FFT",
    "CUDNN_CONVOLUTION_BWD_DATA_ALGO_FFT_TILING",
    "CUDNN_CONVOLUTION_BWD_DATA_ALGO_WINOGRAD",
    "CUDNN_CONVOLUTION_BWD_DATA_ALGO_WINOGRAD_NONFUSED"};
static const char math_types[3][50] = {"CUDNN_DEFAULT_MATH",
                                       "CUDNN_TENSOR_OP_MATH",
                                       "CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION"};
static constexpr int N_MODE = 2;
static constexpr cudnnConvolutionMode_t MODES[N_MODE] = {
    CUDNN_CONVOLUTION, CUDNN_CROSS_CORRELATION};

class convBackwardDataCudnn : public Kernel {

    std::tuple<void *, void *, void *, cudnnTensorDescriptor_t,
               cudnnFilterDescriptor_t, cudnnTensorDescriptor_t,
               cudnnConvolutionDescriptor_t, cudnnActivationDescriptor_t,
               cudnnTensorDescriptor_t>
    createCuDNNDescriptor(
        const Ref<ConvBaseObj> &op,
        const ConvTransposedCuDnnPerfRecordObj &record) const {
        // 获取输入、权重、输出
        const auto &input = op->getInputs(0);
        const auto &weight = op->getInputs(1);
        void* inData = input->getRawDataPtr<void*>();
        void* knData = weight->getRawDataPtr<void*>();
        void* outData = op->getOutput()->getRawDataPtr<void*>();

        // bias 可选
        cudnnTensorDescriptor_t biasDesc = nullptr;
        void* biasData = nullptr;
        if (op->getInputs().size() > 2 && op->getBias() != nullptr && !op->getBias()->isNull()) {
            biasData = op->getBias()->getRawDataPtr<void*>();
            checkCudnnError(cudnnCreateTensorDescriptor(&biasDesc));
            int M = op->getOutput()->getDims()[1]; // 输出通道数
            int ndim = static_cast<int>(op->getOutput()->getDims().size() - 2);
            std::vector<int> dims(ndim + 2, 1);
            dims[0] = 1;
            dims[1] = M;
            std::vector<int> strides(ndim + 2, 1);
            checkCudnnError(cudnnSetTensorNdDescriptor(
                biasDesc, cudnnDataTypeConvert(op->getOutput()->getDType()),
                dims.size(), dims.data(), strides.data()
            ));
        }
        // input descriptor
        cudnnTensorDescriptor_t inDesc;
        checkCudnnError(cudnnCreateTensorDescriptor(&inDesc));
        auto inputDims = input->getDims();
        std::vector<int> inStrides(inputDims.size(), 1);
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
            MODES[record.mode], cudnnDataTypeConvert(input->getDType())
        ));
        if (op->getNumGroups() > 1) {
            checkCudnnError(cudnnSetConvolutionGroupCount(convDesc, op->getNumGroups()));
        }

        // activation descriptor（不激活）
        cudnnActivationDescriptor_t actDesc;
        checkCudnnError(cudnnCreateActivationDescriptor(&actDesc));
        checkCudnnError(cudnnSetActivationDescriptor(
            actDesc, CUDNN_ACTIVATION_IDENTITY, CUDNN_NOT_PROPAGATE_NAN, 0
        ));

        // output descriptor（直接用 OP/inferShape 的输出 shape）
        cudnnTensorDescriptor_t outDesc;
        checkCudnnError(cudnnCreateTensorDescriptor(&outDesc));
        auto opOutDims = op->getOutput()->getDims();
        std::vector<int> outStrides(opOutDims.size(), 1);
        checkCudnnError(cudnnSetTensorNdDescriptor(
            outDesc, cudnnDataTypeConvert(input->getDType()),
            opOutDims.size(), opOutDims.data(), outStrides.data()
        ));

        return std::make_tuple(inData, knData, outData, inDesc, knDesc, biasDesc,
                               convDesc, actDesc, outDesc);
    }

    bool cuDNNUnfused(const Ref<ConvBaseObj> &op,
                      const ConvTransposedCuDnnPerfRecordObj &record,
                      const CudaRuntimeObj *context) const {
        cudnnStatus_t stat;

        const auto &[inData, knData, outData, inDesc, knDesc, biasDesc,
                     convDesc, actDesc, outDesc] =
            createCuDNNDescriptor(op, record);
        size_t wsSize = record.workspaceSize;
        CudaPtr wsData = context->getWorkspace(wsSize);
        float alpha = 1.f, beta = 0.f;

        stat = cudnnConvolutionBackwardData(
            context->cudnnHandle(), &alpha, knDesc, knData, inDesc, inData,
            convDesc, ALGOS[record.algo], wsData, wsSize, &beta, outDesc,
            outData);
        if (stat != CUDNN_STATUS_SUCCESS)
            return false;

        // bias 融合：elementwise加法
        if (biasDesc && op->getBias() != nullptr && !op->getBias()->isNull()) {
            float alpha_bias = 1.f, beta_bias = 1.f;
            void* biasData = op->getBias()->getRawDataPtr<void*>();
            stat = cudnnAddTensor(
                context->cudnnHandle(),
                &alpha_bias, biasDesc, biasData,
                &beta_bias, outDesc, outData
            );
            if (stat != CUDNN_STATUS_SUCCESS)
                return false;
        }

        checkCudnnError(cudnnDestroyTensorDescriptor(outDesc));
        checkCudnnError(cudnnDestroyActivationDescriptor(actDesc));
        checkCudnnError(cudnnDestroyConvolutionDescriptor(convDesc));
        if (biasDesc) checkCudnnError(cudnnDestroyTensorDescriptor(biasDesc));
        checkCudnnError(cudnnDestroyFilterDescriptor(knDesc));
        checkCudnnError(cudnnDestroyTensorDescriptor(inDesc));
        return true;
    }

    void compute(const Operator &op, const RuntimeObj *context) const override {
        // with paramters in default ctor
        auto record = make_ref<ConvTransposedCuDnnPerfRecordObj>();
        IT_ASSERT(op->getDType() == DataType::Float32);
        compute(op, record, context);
    }

    PerfRecord tune(const Operator &_op,
                    const RuntimeObj *_context) const override {
        ConvTransposedCuDnnPerfRecordObj ret;
        ret.time = std::numeric_limits<double>::max();
        auto context = dynamic_cast<const CudaRuntimeObj *>(_context);
        auto op = as<ConvBaseObj>(_op);
        // Both modes have the same performance. Only run
        // cross-correlation.
        int algo_to_run =
            (op->getOpType() == OpType::ConvTransNHWC) ? 2 : N_ALGO;
        for (int mode = 1; mode < 2; mode++) {
            // Try every possible algorithm of convolution
            for (int algo = 0; algo < algo_to_run; algo++) {
                ConvTransposedCuDnnPerfRecordObj record;
                record.mode = mode;
                record.algo = algo;
                cudnnStatus_t stat;
                const auto &[inData, knData, outData, inDesc, knDesc, biasDesc,
                             convDesc, actDesc, outDesc] =
                    createCuDNNDescriptor(op, record);

                // get workspace
                stat = cudnnGetConvolutionBackwardDataWorkspaceSize(
                    context->cudnnHandle(), knDesc, inDesc, convDesc, outDesc,
                    ALGOS[record.algo], &record.workspaceSize);
                if (stat != CUDNN_STATUS_SUCCESS)
                    continue;

                CudaPtr wsData = context->getWorkspace(record.workspaceSize);
                float alpha = 1.f, beta = 0.f;

                stat = cudnnConvolutionBackwardData(
                    context->cudnnHandle(), &alpha, knDesc, knData, inDesc,
                    inData, convDesc, ALGOS[record.algo], wsData,
                    record.workspaceSize, &beta, outDesc, outData);
                if (stat != CUDNN_STATUS_SUCCESS)
                    continue;
                record.time = timeit(
                    [&]() {
                        cudnnConvolutionBackwardData(
                            context->cudnnHandle(), &alpha, knDesc, knData,
                            inDesc, inData, convDesc, ALGOS[record.algo],
                            wsData, record.workspaceSize, &beta, outDesc,
                            outData);
                    },
                    [&]() { context->sync(); });
                // printf("mode:%d algo:%d :%.8lf\n", mode, algo, record.time);

                // Update the tune result
                if (ret.time > record.time)
                    ret = record;
                checkCudnnError(cudnnDestroyTensorDescriptor(outDesc));
                checkCudnnError(cudnnDestroyActivationDescriptor(actDesc));
                checkCudnnError(cudnnDestroyConvolutionDescriptor(convDesc));
                checkCudnnError(cudnnDestroyTensorDescriptor(biasDesc));
                checkCudnnError(cudnnDestroyFilterDescriptor(knDesc));
                checkCudnnError(cudnnDestroyTensorDescriptor(inDesc));
            }
        }
        // printf("the best algo is %d, the best conv mode is %d\n",
        // ret.algo,
        //        ret.mode);
        IT_ASSERT(ret.time < std::numeric_limits<double>::max(), "No valid "
                                                                 "algorithm "
                                                                 "found");
        return make_ref<ConvTransposedCuDnnPerfRecordObj>(ret);
    }

    void compute(const Operator &_op, const PerfRecord &_record,
                 const RuntimeObj *_context) const override {
        auto op = as<ConvBaseObj>(_op);
        auto record = as<ConvTransposedCuDnnPerfRecordObj>(_record);
        auto context = dynamic_cast<const CudaRuntimeObj *>(_context);
        bool success = cuDNNUnfused(op, *record, context);
        IT_ASSERT(success);
    }
};

REGISTER_KERNEL(Device::CUDA, OpType::ConvTranspose, convBackwardDataCudnn,
                "ConvTranposed_cuDNN_CUDA");
REGISTER_KERNEL(Device::CUDA, OpType::ConvTransNHWC, convBackwardDataCudnn,
                "ConvTranposedNHWC_cuDNN_CUDA");

} // namespace infini
