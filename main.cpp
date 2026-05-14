#include "classify.hpp"
#include <opencv2/core/base.hpp>
#include <algorithm> 
#include <vector>    
#include <filesystem>

/////MAIN CREATOR JURI FARRUKU


cv::Ptr < cv::ml::SVM > createSVM ( cv::Mat data, cv::Mat labels, std::string kernelType )
{
    CV_Assert( data.type() == CV_32F );
    CV_Assert( labels.type() == CV_32S);
    CV_Assert( data.rows == labels.rows);

    auto svm = cv::ml::SVM::create();  //Crea SVM


    // Set Kernel
    if (kernelType == "BOW")
    {
        std::cout << "Using SVM Kernel: CHI2 (for BoW)\n";
        svm->setKernel( cv::ml::SVM::CHI2 );
    }
    else // For Hog
    {
        std::cout << "Using SVM Kernel: RBF (for HOG)\n";
        svm->setKernel( cv::ml::SVM::RBF );
    }

    //Auto train -> just one time once we have optimal features
    cv::Ptr < cv::ml::TrainData > td = cv::ml::TrainData::create( data, cv::ml::ROW_SAMPLE, labels );

    svm->trainAuto( td, 10 );
    
    return svm;
}

///PROB DA CANCELLARE
cv::Ptr < cv::ml::RTrees > createRTrees ( cv::Mat data, cv::Mat labels )
{
    CV_Assert( data.type() == CV_32F );
    CV_Assert( labels.type() == CV_32S);
    CV_Assert( data.rows == labels.rows);

    // Create classifiers
    auto rtrees = cv::ml::RTrees::create();

    // 500 trees
    rtrees -> setMaxDepth(15);
    rtrees -> setMinSampleCount(5);
    rtrees -> setTermCriteria(cv::TermCriteria(cv::TermCriteria::MAX_ITER + cv::TermCriteria::EPS, 500, 0.01));

    // Training Data
    cv::Ptr < cv::ml::TrainData > td = cv::ml::TrainData::create( data, cv::ml::ROW_SAMPLE, labels );

    rtrees->train( td );

    return rtrees;
}


//Creates gates svms
cv::Ptr < cv::ml::SVM > createGate ( cv::Mat data, std::string type )
{
    cv::Ptr<cv::ml::SVM> gate = cv::ml::SVM::create();
    gate -> setType( cv::ml::SVM::ONE_CLASS );
    gate -> setKernel( cv::ml::SVM::RBF );

    //We try with the heuristic but not easy to set
    
    int n_samples = std:: min(500, data.rows);
    cv::Mat sample;
    
    //Get random rows
    std::vector<int> indices( data.rows );
    for( int i = 0; i < data.rows; i++ ) 
    {
        indices[i] = i;
    }

    cv::randShuffle(indices);

    for( int i = 0; i < n_samples; i++ )
    {
        sample.push_back(data.row(indices[i]));
    }

    //Compute distances
    std::vector<double> distances;

    for ( int i = 0; i < n_samples; i++ ) 
    {
        for ( int j = i + 1; j < n_samples; j++ ) 
        {
            distances.push_back( cv::norm( sample.row(i), sample.row(j), cv::NORM_L2SQR ) );
        }
    }

    //Median is used
    std::nth_element(distances.begin(), distances.begin() + distances.size() / 2, distances.end());
    double median_sq_dist = distances[distances.size() / 2];

    //Compute our heuristic
    double gamma = 1.0 / median_sq_dist;

    if ( type == "BOW" )
    {
        gate -> setNu(0.1); 
        gate -> setGamma( 3 * gamma ); 
    }
    else
    {
        gate -> setNu( 0.2 ); 
        gate -> setGamma( gamma/3 ); 
    }

    cv::Mat y( data.rows, 1, CV_32S, cv::Scalar(1) );
    cv::Ptr < cv::ml::TrainData > td = cv::ml::TrainData::create( data, cv::ml::ROW_SAMPLE, y);
    gate -> train( td );
    
    return gate;
}



cv::Mat computePrototypes( const cv::Mat& data, const cv::Mat& labels, int numClasses )
{
    CV_Assert( data.rows == labels.rows );
    CV_Assert( labels.type() == CV_32S );

    cv::Mat prototypes;
    int numFeatures = data.cols;


    for ( int k = 0; k < numClasses; k++ ) // For each class
    {
        cv::Mat class_data; 
        
        //Iterate thorugh each row
        for ( int i = 0; i < data.rows; i++ )
        {
            // If is from the class, push
            if (labels.at< int >( i, 0 ) == k )
            {
                class_data.push_back( data.row( i ) );
            }
        }

        //Prototype computed as average
        cv::Mat prototype_row;
        
        cv::reduce(class_data, prototype_row, 0, cv::REDUCE_AVG);

        prototype_row.convertTo( prototype_row, CV_32F );
        
        //Save it
        prototypes.push_back(prototype_row); // Ora non crasherà più
    }
    
    return prototypes;
}


float classifyByCentroidsBOW ( cv::Mat centroids, cv::Mat test_histogram )
{
    int finalLabel;
    float minDist = 10000000; // Distanza minima

    for (int k = 0; k < centroids.rows; k++)
    {
        double dist = cv::compareHist(test_histogram, centroids.row(k), cv::HISTCMP_CHISQR_ALT);

        if ( dist < minDist ) 
        {
            minDist = dist;
            finalLabel = k;
        }
    }

    return minDist;

}


cv::Mat computeIDF( const cv::Mat& X_bow )
{
    int N_images = X_bow.rows;
    int K_clusters = X_bow.cols;


    //Compute df
    cv::Mat df = cv::Mat::zeros(1, K_clusters, CV_32F);

    for ( int i = 0; i < N_images; i++ ) 
    {
        for ( int j = 0; j < K_clusters; j++ ) 
        {
            //If word j is in image i
            if ( X_bow.at< float >( i, j ) > 0 ) 
            {
                df.at< float >( 0, j )++;
            }
        }
    }

    cv::Mat idf;
    cv::Mat numerator = cv::Mat(1, K_clusters, CV_32F, cv::Scalar(N_images + 1.0));
    cv::Mat denominator;
    cv::add(df, cv::Scalar(1.0), denominator);
    
    cv::Mat division;
    cv::divide( numerator, denominator, division );
    
    cv::log( division, idf );

    return idf;
}



cv::Mat applyTfIdf(cv::Mat hist, const cv::Mat& idf_weights)
{

    cv::multiply(hist, idf_weights, hist); 

    cv::sqrt(hist, hist);

    cv::normalize(hist, hist, 1.0, 0.0, cv::NORM_L2);
    
    return hist;
}