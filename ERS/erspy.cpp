#include <boost/python.hpp>
#include <boost/python/numpy.hpp>
#include <iostream>
#include <string>
#include <stdlib.h>

#include "MERCLazyGreedy.h"
#include "MERCInputImage.h"
#include "MERCOutputImage.h"
#include "Image.h"
#include "ImageIO.h"
#include <boost/python/numpy/dtype.hpp>

using namespace boost::python;
using namespace std;

class ErsPy {
public:
    ErsPy() : lambda_(0.5), sigma_(5.0) {}
    double lambda_;
    double sigma_;
    void SetLambda(double lambda) { lambda_ = lambda; }
    void SetSigma(double sigma) { sigma_ = sigma; }
    object ComputeSegmentation(numpy::ndarray& inputImg, int nC) {
        // 确保输入数组是正确的类型和形状
        assert(inputImg.get_nd() == 2 || inputImg.get_nd() == 3);
        numpy::dtype dtype = inputImg.get_dtype();

        int height = inputImg.shape(0);
        int width = inputImg.shape(1);

        bool isRGB = (inputImg.get_nd() == 3);

        // 创建输入图像
        Image<uchar> inputImage;
        inputImage.Resize(width, height, false);

        // 从 Python 对象读取图像数据
        auto data = inputImg.get_data();
        uchar* imgData = reinterpret_cast<uchar*>(data);
        for (int col = 0; col < width; col++)
            for (int row = 0; row < height; row++)
                inputImage.Access(col, row) = imgData[row * width + col];

        MERCInputImage<uchar> input;
        input.ReadImage(&inputImage, 1);

        // Entropy rate superpixel segmentation
        MERCLazyGreedy merc;
        merc.ClusteringTreeIF(input.nNodes_, input, 0, sigma_, lambda_ * 1.0 * nC, nC);

        vector<int> label = MERCOutputImage::DisjointSetToLabel(merc.disjointSet_);
        float* out = new float[height * width];
        for (int i = 0; i < height * width; i++)
            out[i] = static_cast<float>(label[i]);

        // 创建输出 NumPy 数组
        boost::python::tuple shape = boost::python::make_tuple(height, width);
        numpy::ndarray outputArray = numpy::zeros(shape, numpy::dtype::get_builtin<float>());

        // 将数据复制到输出数组
        std::memcpy(outputArray.get_data(), out, height * width * sizeof(float));

        delete[] out;
        return outputArray;
    }
};

BOOST_PYTHON_MODULE(erspy) {
    numpy::initialize();
    class_<ErsPy>("ers")
        .def("ComputeSegmentation", &ErsPy::ComputeSegmentation)
        .def("SetSigma", &ErsPy::SetSigma)
        .def("SetLambda", &ErsPy::SetLambda);
}