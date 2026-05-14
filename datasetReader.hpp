#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/core/fast_math.hpp>
#include <opencv2/core/cvstd.hpp>
#include <opencv2/features2d.hpp>
#include <iostream>
#include "bow.hpp"
#include "flower.hpp"
#include "datasetReader.hpp"
#include <opencv2/ml.hpp>
#include <filesystem>
#pragma once

cv::Ptr < cv::ml::SVM > createSVM ( cv::Mat data, cv::Mat labels, std::string kernelType );

cv::Ptr < cv::ml::RTrees > createRTrees ( cv::Mat data, cv::Mat labels );

cv::Ptr < cv::ml::SVM > createGate ( cv::Mat data, std::string type );

cv::Mat computePrototypes(const cv::Mat& data, const cv::Mat& labels, int numClasses);

float classifyByCentroidsBOW ( cv::Mat centroids, cv::Mat test_histogram );

cv::Mat computeIDF(const cv::Mat& X_bow);

cv::Mat applyTfIdf(cv::Mat hist, const cv::Mat& idf_weights);

void trainAndSaveOvA(cv::Mat data, cv::Mat labels, std::string kernelType, std::string folderName);

