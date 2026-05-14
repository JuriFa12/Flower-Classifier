#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/core/fast_math.hpp>
#include <opencv2/core/cvstd.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/objdetect.hpp> 
#include "flower.hpp"
#pragma once


cv::Mat codebookGenerator ( std::vector < cv::String > dir_names, std::vector < FlowerClassHistograms >& flowers );

void addDescriptorBOW ( std::vector< cv::String > images_path, cv::Ptr<cv::SIFT> sift, cv::BOWKMeansTrainer& trainer, FlowerClassHistograms& flower);

void computeFlowerClassDatasetHistogram ( cv::BOWImgDescriptorExtractor& hist_extractor, std::vector< cv::String > dir_names, std::vector < FlowerClassHistograms >& flowers, cv::Mat& data, cv::Mat& labels );

void HOGTrainingComputer( std::vector < cv::String > dir_names, cv::HOGDescriptor& hog, cv::Mat& X, cv::Mat& y );

void ColorTrainingComputer( std::vector < cv::String > dir_names, bool useHogResize, cv::Mat& X, cv::Mat& y );

cv::Mat computeColorHistogram( const cv::Mat& img, bool useHogResize );

cv::Mat computeRootSIFT(const cv::Mat& siftDescriptors);


cv::Mat HealthFeatures(const cv::Mat &img, const std::string& species);

cv::Mat getSmartMask(const cv::Mat& img, const std::string& species);

cv::Mat extractFlowerROI(const cv::Mat& img, const std::string& species, int resize_dim );

cv::Mat rotateImage(const cv::Mat& source, double angle);

void LoadAugmentedHealthData(const cv::String& folder_path, const std::string& species_name, int label, cv::Mat& X, cv::Mat& y);

bool isAFlower(const cv::Mat& img);

bool extractROI(const cv::Mat& img, cv::Mat& roi);

cv::Mat computeLBP(const cv::Mat& src);










