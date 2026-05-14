#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/core/fast_math.hpp>
#include <opencv2/core/cvstd.hpp>
#include <opencv2/features2d.hpp>
#include <iostream>
#pragma once



struct FlowerClassHistograms 
{
    std::string class_names;       // es. "1_euro", "50_cents", ecc. ----> VEDERE SE SERVE
    std::vector< cv::Mat > histograms;     // N x K (N campioni, K parole del vocabolario, tipo CV_32F)
    std::vector < cv::Mat > dataset_descriptor;
    std::vector < std::vector < cv::KeyPoint > > dataset_keypoints;
    int label;
    cv::Mat data;
    cv::Mat histogramMean;


    void addHistogram( cv::Mat new_histogram)
    {
        histograms.push_back(new_histogram);

    }

    void addDescriptor( cv::Mat new_descriptor)
    {
        dataset_descriptor.push_back(new_descriptor);
    }

    void addKeypoints( std::vector < cv::KeyPoint > new_kp)
    {
        dataset_keypoints.push_back(new_kp);
    }

};