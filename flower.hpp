#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/core/fast_math.hpp>
#include <opencv2/core/cvstd.hpp>
#include <opencv2/features2d.hpp>
#pragma once


std::vector< cv::String > readDatasetImage( cv::String img_directory );

cv::Mat applyMask(const cv::Mat& img, const cv::Mat& mask);

cv::Mat resizeImage ( cv::Mat img );



