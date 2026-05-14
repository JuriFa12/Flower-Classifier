#include "bow.hpp"
#include "flower.hpp"
#include <opencv2/saliency.hpp>
#include "datasetReader.hpp"
#include <limits> 


/////MAIN CREATOR JURI FARRUKU



//Function used to generated the codebook of descriptors which will be used
cv::Mat codebookGenerator ( std::vector < cv::String > dir_names, std::vector < FlowerClassHistograms >& flowers)
{
    //Vector of strings that will contain all of the paths of the photos
    std::vector < cv::String > daisy_images_path = readDatasetImage( dir_names[0] );
    std::vector < cv::String > dandelions_images_path = readDatasetImage( dir_names[1] );
    std::vector < cv::String > roses_images_path = readDatasetImage( dir_names[2] );
    std::vector < cv::String > sunflowers_images_path = readDatasetImage( dir_names[3] );
    std::vector < cv::String > tulips_images_path = readDatasetImage( dir_names[4] );

    //Create the BOWTrainer used to generate the codebook
    cv::TermCriteria tc ( cv::TermCriteria::EPS + cv::TermCriteria::MAX_ITER, 30, 0.01); ///PROVA CRITERI
    int nCluster = 512;
    int attempts = 3;
    int flags = cv::KMEANS_PP_CENTERS;
    cv::BOWKMeansTrainer trainer = cv::BOWKMeansTrainer( nCluster, tc, attempts, flags ); //Tentiamo con 500 cluster

    //Create SIFT extractor ---vedere se usare SIFT o altro
    cv::Ptr<cv::SIFT> sift = cv::SIFT::create ( 300 ); //Prima con 300


    //Add descriptors for each directory ---> VEDERE SE SNELLIRE
    addDescriptorBOW( daisy_images_path, sift, trainer, flowers[0] );
    addDescriptorBOW( dandelions_images_path, sift, trainer, flowers[1] );
    addDescriptorBOW( roses_images_path, sift, trainer, flowers[2] );
    addDescriptorBOW( sunflowers_images_path, sift, trainer, flowers[3] );
    addDescriptorBOW( tulips_images_path, sift, trainer, flowers[4] );

    cv::Mat codebook = trainer.cluster();


    return codebook;


}



//Used to add a set of descriptors to an element BOWKMeansTrainer
void addDescriptorBOW ( std::vector< cv::String > images_path, cv::Ptr<cv::SIFT> sift, cv::BOWKMeansTrainer& trainer, FlowerClassHistograms& flower )
{
    

    for (int i = 0; i < images_path.size(); i++) //Iterate through all images of the directory
    {
        std::vector < cv::KeyPoint > kp; //Used to store found keypoints
        cv::Mat dscp = cv::Mat(); //Used to store found descriptors
        cv::Mat temp = cv::imread( images_path[i] ); //Reads one image from the directory
        cv::Mat roi;

        if(temp.empty()) continue;

        if(!extractROI(temp,roi)) 
        {
            roi = temp;
        }

        //Resize image
        roi= resizeImage( roi );

        sift -> detectAndCompute( temp, cv::noArray(), kp, dscp ); //Compute kp and descriptors

        if (!dscp.empty())
        {
            dscp = computeRootSIFT( dscp );   // Compute RootSIFT
            flower.addDescriptor( dscp ); //Saves the descriptor in struct Coin, useful in order to compute histograms later
            flower.addKeypoints ( kp );

            trainer.add( dscp ); //Add descriptors to Trainer //PROVA

        }
        else
        {
            //Done to mantain same size
            flower.addDescriptor( cv::Mat() ); 
            flower.addKeypoints ( std::vector<cv::KeyPoint>() );
            continue;
        }
        

    }

}


//Functions used to compute the histogram of the images in the dataset
void computeFlowerClassDatasetHistogram ( cv::BOWImgDescriptorExtractor& hist_extractor, std::vector< cv::String > dir_names, std::vector < FlowerClassHistograms >& flowers,  cv::Mat& data, cv::Mat& labels  ) 
{

    std::cout << "Creating dataset histograms...\n";

    //Iterate through all directories
    for (int i = 0; i < dir_names.size(); i++)
    {
        std::vector< cv::String > img_names = readDatasetImage(dir_names[i]); //Obtain all images in the directory being processed

        for (int j = 0; j < img_names.size(); j++) //Iterate through all images in the directory
        {   
            
            cv::Mat descriptor = flowers[i].dataset_descriptor[j]; //Get descriptor of image j of class i (saved before hand)
            cv::Mat img_histogram; //Here we will have the histogram of the image

            if ( descriptor.empty() )
            {
                // SIFT did not found anything
                int dictSize = hist_extractor.getVocabulary().rows; 
                img_histogram = cv::Mat::zeros( 1, dictSize, CV_32F );
            }
            else
            {
                hist_extractor.compute(descriptor, img_histogram); //Compute the histogram using the descriptors
                cv::normalize(img_histogram, img_histogram, 1.0, 0.0, cv::NORM_L2);

            }

            flowers[i].addHistogram(img_histogram); //Add the histogram to the class
            flowers[i].data.push_back( img_histogram ); //Add histogram as row of member "data"
            data.push_back( img_histogram ); //Insert histogram (dataset for svm)
    		labels.push_back( (int)flowers[i].label ); //Label of the data point

        }



    }

    std::cout << "Completed\n";


}

//Functon used to compute HOG Descriptors of the Training Set
void HOGTrainingComputer( std::vector < cv::String > dir_names, cv::HOGDescriptor& hog, cv::Mat& X, cv::Mat& y )
{

    for ( int i = 0; i < dir_names.size(); i++ ) //For each director
    {
        //Read name of files
        std::vector< cv::String > img_names = readDatasetImage( dir_names[i] );

        //For each image
        for ( int j = 0; j < img_names.size(); j++ )
        {
            //Read image, if empty -> skip
            cv::Mat temp = cv::imread(img_names[j]);
            if(temp.empty()) continue;

            // --- PREPROCESSING ---
            cv::Mat roi;
            if(!extractROI(temp, roi))
            roi = temp;
            // --------------------

            cv::resize(roi, roi, hog.winSize);
            std::vector< float > descriptor;
            hog.compute(roi, descriptor);
            

            X.push_back( cv::Mat( descriptor ).t() );
            y.push_back( i );
        }
    }
}

//Function used to compute a histogram of colors given an image
cv::Mat computeColorHistogram( const cv::Mat& img, bool useHogResize )
{
    //Resize image -> to HOG or BOW Dimension
    cv::Mat temp;
    cv::Mat roi;

    if(!extractROI(img, roi))
    roi = img;

    if ( useHogResize ) 
    {
        //For Hog
        cv::resize(roi, temp, cv::Size(64, 128));
    } 
    else 
    {
        //For BOW
        temp = resizeImage( roi.clone() );
    }

    // Convert in HSV
    cv::Mat hsv;
    cv::cvtColor( temp, hsv, cv::COLOR_BGR2HSV );

    // Parameters for Histogram ( bins, ranges, etc)
    int h_bins = 30;
    int s_bins = 32;
    int histSize[] = { h_bins, s_bins };
    float h_ranges[] = { 0, 180 };
    float s_ranges[] = { 0, 256 };
    const float* ranges[] = { h_ranges, s_ranges };
    int channels[] = { 0, 1 };

    //Compute and Normalize histogram
    cv::Mat hist;
    cv::calcHist( &hsv, 1, channels, cv::Mat(), hist, 2, histSize, ranges, true, false );
    cv::normalize( hist, hist, 0, 1, cv::NORM_MINMAX, -1, cv::Mat() );

    return hist.reshape(1, 1);
}


//Function used to compute all histograms of the dataset
void ColorTrainingComputer( std::vector < cv::String > dir_names, bool useHogResize, cv::Mat& X, cv::Mat& y )
{
    for ( int i = 0; i < dir_names.size(); i++ ) // For each directory
    {
        //Read images' names
        std::vector< cv::String > img_names = readDatasetImage( dir_names[i] );

        for (int j = 0; j < img_names.size(); j++) // For each image
        {
            //Read image
            cv::Mat temp = cv::imread( img_names[j] );
            if ( temp.empty() ) continue;

            //Compute color histogram
            cv::Mat hist = computeColorHistogram( temp, useHogResize );

            //Add to dataset
            X.push_back( hist );
            y.push_back( i );
        }
    }
}


//Computes rootsift
cv::Mat computeRootSIFT(const cv::Mat& siftDescriptors)
{
    //Check type --> ha dato problemi ogni tanto
    CV_Assert(siftDescriptors.type() == CV_32F);

    cv::Mat rootSiftDescriptors;
    
    //For each descriptor
    for ( int i = 0; i < siftDescriptors.rows; i++ )
    {
        cv::Mat row = siftDescriptors.row(i);
        
        //Normalize
        cv::normalize(row, row, 1.0, 0.0, cv::NORM_L1);

        cv::sqrt(row, row);
        
        rootSiftDescriptors.push_back(row);
    }
    
    return rootSiftDescriptors;
}

// third method based on lbp features based on the texture 
cv::Mat computeLBP(const cv::Mat& src) {
    cv::Mat gray;
    if (src.channels() == 3)
        cv::cvtColor(src, gray, cv::COLOR_BGR2GRAY);
    else
        gray = src.clone();

    
    cv::Mat lbpImg = cv::Mat::zeros(gray.rows - 2, gray.cols - 2, CV_8UC1);

    // lbp with window of size 3x3
    for(int i = 1; i < gray.rows - 1; i++) {
        for(int j = 1; j < gray.cols - 1; j++) {
            unsigned char center = gray.at<unsigned char>(i, j);
            unsigned char code = 0;
            
            // compare each pixel of the size with the center and create a binary code
            code |= (gray.at<unsigned char>(i-1, j-1) >= center) << 7;
            code |= (gray.at<unsigned char>(i-1, j  ) >= center) << 6;
            code |= (gray.at<unsigned char>(i-1, j+1) >= center) << 5;
            code |= (gray.at<unsigned char>(i  , j+1) >= center) << 4;
            code |= (gray.at<unsigned char>(i+1, j+1) >= center) << 3;
            code |= (gray.at<unsigned char>(i+1, j  ) >= center) << 2;
            code |= (gray.at<unsigned char>(i+1, j-1) >= center) << 1;
            code |= (gray.at<unsigned char>(i  , j-1) >= center) << 0;

            lbpImg.at<unsigned char>(i-1, j-1) = code;
        }
    }

    // compute histogram
    int histSize = 256;
    float range[] = { 0, 256 };
    const float* histRange = { range };
    cv::Mat lbp_hist;
    cv::calcHist(&lbpImg, 1, 0, cv::Mat(), lbp_hist, 1, &histSize, &histRange, true, false);

    // normalize 
    cv::normalize(lbp_hist, lbp_hist, 1.0, 0.0, cv::NORM_L2);
    
    return lbp_hist.t(); // 1x256
}



cv::Mat getSmartMask(const cv::Mat& img, const std::string& species)
{
    // work in hsv space 
    cv::Mat hsv, mask, mask_g;
    cv::cvtColor(img, hsv, cv::COLOR_BGR2HSV);

    //range of greens that we will use to deal with grass
    cv::inRange(hsv, cv::Scalar(25, 12, 5), cv::Scalar(102, 255, 255), mask_g);

    int k_size = 5; //size of the kernel

    if (species == "sunflowers")
    {
        cv::Mat mask_y, mask_d;
        // range of yellows of petals
        cv::inRange(hsv, cv::Scalar(10, 50, 20), cv::Scalar(50, 255, 255), mask_y);
        // Center of the flower that deals with darker colors
        cv::inRange(hsv, cv::Scalar(0, 0, 0), cv::Scalar(180, 255, 80), mask_d); 
        
        cv::bitwise_or(mask_y, mask_d, mask);
        k_size = 10; // Kernel for sunflowers, bigger to not lose the center
    }
    else if (species == "dandelion")
    {
        cv::Mat y, w;

        cv::inRange(hsv, cv::Scalar(18, 80, 80), cv::Scalar(38, 255, 255), y); //yellow ranges
        cv::inRange(hsv, cv::Scalar(0, 0, 150), cv::Scalar(180, 60, 255), w); // white ranges
        cv::bitwise_or(y, w, mask);
        k_size = 15; // Kernel for dandelios, big in order to not lose petals
    }
    else
    {
        std::vector<cv::Mat> channels;
        cv::split(hsv, channels); // divide into H,S,V channels
        cv::Mat m_sat, m_white;
        
        // S > 60
        cv::threshold(channels[1], m_sat, 60, 255, cv::THRESH_BINARY);
        // low saturation and high luminosity
        cv::inRange(hsv, cv::Scalar(0, 0, 185), cv::Scalar(180, 50, 255), m_white);
        
        cv::bitwise_or(m_sat, m_white, mask);
        k_size = 5; // Kernel is smaller because the flower is already compact
    }

    // we subtract green ranges from the image
    cv::bitwise_and(mask, ~mask_g, mask);

    //closing operation 
    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(k_size, k_size));
    cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, kernel);
    
    return mask;
}


cv::Mat extractFlowerROI(const cv::Mat& img, const std::string& species, int resize_dim )
{
    //obtain the mask using the function defined previously 
    cv::Mat mask = getSmartMask(img, species);
    
    // find the external contours (flower shape)
    std::vector<std::vector<cv::Point>> contours_fill;
    cv::findContours(mask, contours_fill, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    for (const auto& c : contours_fill) {
        if (cv::contourArea(c) > 1000) {
            cv::drawContours(mask, std::vector<std::vector<cv::Point>>{c}, 0, cv::Scalar(255), -1);
        }
    }

    //recalculate the contours 
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    if (contours.empty()) return cv::Mat();

    //select best contours looking at the area and the distance from the center 
    int best_idx = -1;
    double max_score = -1;
    cv::Point2f img_center(img.cols / 2.0f, img.rows / 2.0f);

    for (size_t i = 0; i < contours.size(); i++) {
        double area = cv::contourArea(contours[i]);
        if (area < 1500) continue; // Ignore noisy areas
        
        // we compute center of mass of the contour
        cv::Moments m = cv::moments(contours[i]);
        if (m.m00 == 0) continue;
        cv::Point2f center(m.m10 / m.m00, m.m01 / m.m00);

        double dist = cv::norm(center - img_center);
        
        // we attribute a score to each area on the basis of its centrality in the image and its area
        double score = area / (dist + 1.0);

        if (score > max_score) {
            max_score = score;
            best_idx = (int)i;
        }
    }

    if (best_idx == -1) return cv::Mat();

    // ROI rectangle
    cv::Rect bbox = cv::boundingRect(contours[best_idx]);
    // Padding, in order to not miss some pieces of the flower that were erroneously cut off
    bbox += cv::Size(100, 100);
    bbox -= cv::Point(50, 50);
    // ROI rectangle has to stay within the image
    bbox &= cv::Rect(0, 0, img.cols, img.rows);

    cv::Mat roi = img(bbox).clone();
    
    //create a local mask for the roi
    cv::Mat mask_roi = cv::Mat::zeros(roi.size(), CV_8UC1);
    // we draw the contour shifted in the coordinate of the local image 
    std::vector<cv::Point> shifted_cnt = contours[best_idx];
    for(auto& p : shifted_cnt) { p.x -= bbox.x; p.y -= bbox.y; }
    
    std::vector<std::vector<cv::Point>> final_cnts = {shifted_cnt};
    cv::drawContours(mask_roi, final_cnts, 0, cv::Scalar(255), -1);
    
    // everything outside the contours is black
    cv::Mat final_roi;
    cv::bitwise_and(roi, roi, final_roi, mask_roi);
    cv::resize(final_roi, final_roi, cv::Size(resize_dim, resize_dim));
    
    return final_roi;
}


cv::Mat HealthFeatures(const cv::Mat &img, const std::string& species)
{
    if (img.empty()) return cv::Mat();

    // Extract the flower from the image
    cv::Mat roi = extractFlowerROI(img, species,512);
    if (roi.empty()) return cv::Mat(); // Ritorna vuoto se fallisce

    // Prepare the different forms of the image to extract specific features
    cv::Mat lab, gray;
    cv::cvtColor(roi, lab, cv::COLOR_BGR2Lab);// Lab to distinguish luminosity from color
    cv::cvtColor(roi, gray, cv::COLOR_BGR2GRAY);// to extract features regarding the shape
    std::vector<cv::Mat> planes;
    cv::split(lab, planes);

    // Use the laplacian to determine the luminosity variance in the flower, a healthy flower should have zero or little variation
    cv::Mat lap;
    cv::Laplacian(planes[0], lap, CV_32F);
    cv::Scalar mu, sigma;
    cv::meanStdDev(lap, mu, sigma);
    float lap_var = (float)(sigma[0] * sigma[0]);

    // 4 color features based on the mean and standard deviation on A channel and B channel
    cv::Scalar m_a, s_a, m_b, s_b;
    cv::meanStdDev(planes[1], m_a, s_a);
    cv::meanStdDev(planes[2], m_b, s_b);

    // feature of slower solidity and circularity
    float solidity = 0.0f, circularity = 0.0f;
    cv::Mat bin;
    // Binarization flower = 1 , black pixel = 0
    cv::threshold(gray, bin, 1, 255, cv::THRESH_BINARY);

    std::vector<std::vector<cv::Point>> cnts;
    cv::findContours(bin, cnts, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    
    if (!cnts.empty()) {
        double area = cv::contourArea(cnts[0]);
        double peri = cv::arcLength(cnts[0], true);
        
        //convex hull around the flower
        std::vector<cv::Point> hull;
        cv::convexHull(cnts[0], hull);
        double h_area = cv::contourArea(hull);
        
        // Solidity is the ratio between real area and expected area
        solidity = (float)(area / (h_area + 1e-6));
        
        // Circularity to tell how circular is the shape of the flower
        if (peri > 0) {
            circularity = (float)((4.0 * CV_PI * area) / (peri * peri));
        }
    }

    //Feature mat 
    cv::Mat feat = cv::Mat(1, 7, CV_32F);
    
    feat.at<float>(0,0) = lap_var;
    feat.at<float>(0,1) = (float)s_a[0];
    feat.at<float>(0,2) = (float)s_b[0];
    feat.at<float>(0,3) = (float)m_a[0];
    feat.at<float>(0,4) = (float)m_b[0];
    feat.at<float>(0,5) = solidity;
    feat.at<float>(0,6) = circularity;

    // L2 normalization 
    cv::normalize(feat, feat, 1.0, 0.0, cv::NORM_L2);

    return feat;
}



// Helper function for data augmentation 
cv::Mat rotateImage(const cv::Mat& source, double angle)
{
    cv::Point2f center((source.cols-1)/2.0, (source.rows-1)/2.0);// center of the image
    cv::Mat rot = cv::getRotationMatrix2D(center, angle, 1.0);
    
    // Determine the rectangle that will contain the rotated image without losing pieces of it
    cv::Rect2f bbox = cv::RotatedRect(cv::Point2f(), source.size(), (float)angle).boundingRect2f();

    // correct the rotation matrix
    rot.at<double>(0,2) += bbox.width/2.0 - center.x;
    rot.at<double>(1,2) += bbox.height/2.0 - center.y;

    cv::Mat dst;
    cv::warpAffine(source, dst, rot, bbox.size());
    return dst;
}

// Since the are only 15 healthy samples per species and 15 unhealthy ones data augmentation is necessary
void LoadAugmentedHealthData(const cv::String& folder_path, const std::string& species_name, int label, cv::Mat& X, cv::Mat& y)
{
    std::vector<cv::String> images = readDatasetImage(folder_path + "/*");
    
    
    if (images.empty()) return;

    for (const auto& path : images) 
    {
        cv::Mat img = cv::imread(path);
        if (img.empty()) continue;

        // generation of bases 
        std::vector<cv::Mat> bases;
        bases.push_back(img);  // original image
        
        cv::Mat fh; cv::flip(img, fh, 1); bases.push_back(fh); // horizontal flip
        cv::Mat fv; cv::flip(img, fv, 0); bases.push_back(fv); // vertical flip

        for(const auto& base : bases) {
            for(int angle = 0; angle < 360; angle += 10) {
                cv::Mat aug_img;
                
                // rotate image 
                if(angle == 0) aug_img = base;
                else aug_img = rotateImage(base, angle);

                // estract features using correct species mask
                cv::Mat feat = HealthFeatures(aug_img, species_name);
                
                if(!feat.empty()) {
                    X.push_back(feat);
                    y.push_back(label);
                }
            }
        }
    }
}



bool isAFlower(const cv::Mat& img) {
    if (img.empty()) return false;

    // Filter based on the laplacian operator
    cv::Mat gray, lap;
    cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
    cv::Laplacian(gray, lap, CV_64F);
    cv::Scalar muL, sigL;
    cv::meanStdDev(lap, muL, sigL);
    if ((sigL[0] * sigL[0]) < 10.0) return false;

    // HSV mask 
    cv::Mat hsv, flower_mask;
    cv::cvtColor(img, hsv, cv::COLOR_BGR2HSV);
    cv::Mat mask_warm, mask_cool;
    cv::inRange(hsv, cv::Scalar(0, 20, 20), cv::Scalar(45, 255, 255), mask_warm);
    cv::inRange(hsv, cv::Scalar(90, 20, 20), cv::Scalar(175, 255, 255), mask_cool);
    flower_mask = mask_warm | mask_cool;

    //morphological operations (closure and then opening)
    cv::Mat k_close = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(11, 11));
    cv::Mat k_open = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(3, 3));
    cv::morphologyEx(flower_mask, flower_mask, cv::MORPH_CLOSE, k_close);
    cv::morphologyEx(flower_mask, flower_mask, cv::MORPH_OPEN, k_open);

    // Filtering based on the distribution of the key points
    static cv::Ptr<cv::SIFT> fast_sift = cv::SIFT::create(400); // Veloce
    std::vector<cv::KeyPoint> kp;
    fast_sift->detect(img, kp, flower_mask); // Cerchiamo punti SOLO dove c'è colore

    if (kp.size() < 7) return false; // Troppo pochi dettagli colorati

    //compute the centroid 
    float meanX = 0, meanY = 0;
    for(const auto& k : kp) { meanX += k.pt.x; meanY += k.pt.y; }
    meanX /= kp.size(); meanY /= kp.size();

    // spatial variance
    float spatial_variance = 0;
    for(const auto& k : kp) {
        spatial_variance += std::sqrt(std::pow(k.pt.x - meanX, 2) + std::pow(k.pt.y - meanY, 2));
    }
    float avg_dist = spatial_variance / kp.size();

    // Normalize the distance with respect to the diagonal of the image
    float diagonal = std::sqrt(img.cols*img.cols + img.rows*img.rows);
    float spread_ratio = avg_dist / diagonal;

    // thresholding based on the spread of key points across the image and on the number of them
    if (kp.size() < 20 && spread_ratio > 0.30) return false; 
    if (kp.size() >= 20 && spread_ratio > 0.22) return false;

    // Lab filter
    cv::Mat lab;
    cv::cvtColor(img, lab, cv::COLOR_BGR2Lab);
    std::vector<cv::Mat> planes;
    cv::split(lab, planes);
    cv::Scalar mA, sA, mB, sB;
    cv::meanStdDev(planes[1], mA, sA);
    cv::meanStdDev(planes[2], mB, sB);
    
    if ((sA[0] + sB[0]) < 10.0) return false;

    return true; 
}

//preprocessing step before computing features on training data and test data
bool extractROI(const cv::Mat& img, cv::Mat& roi)
{
    if(img.empty()) return false;

    // compute saliency using opencv function
    cv::Mat saliency;
    auto sal = cv::saliency::StaticSaliencySpectralResidual::create();
    sal->computeSaliency(img, saliency);

    cv::Mat salBin;
    cv::threshold(saliency, salBin, 0.5, 255, cv::THRESH_BINARY);
    salBin.convertTo(salBin, CV_8U);

    // work in hsv space
    cv::Mat hsv, colorMask;
    cv::cvtColor(img, hsv, cv::COLOR_BGR2HSV);

    cv::inRange(hsv,
                cv::Scalar(0, 40, 40),
                cv::Scalar(180, 255, 255),
                colorMask);

    // get complete mask based on saliency and hsv color mask
    cv::Mat mask;
    cv::bitwise_or(salBin, colorMask, mask);

    // morphological operation of closure with kernel size 9x9
    cv::morphologyEx(mask, mask, cv::MORPH_CLOSE,
        cv::getStructuringElement(cv::MORPH_ELLIPSE, {9,9}));

    //contours computed using opencv function 
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours,
                     cv::RETR_EXTERNAL,
                     cv::CHAIN_APPROX_SIMPLE);

    if(contours.empty())
        return false;

    int best = 0;
    double bestArea = 0;

    for(int i=0;i<contours.size();i++){
        double a = cv::contourArea(contours[i]);
        if(a > bestArea){
            bestArea = a;
            best = i;
        }
    }

    cv::Rect box = cv::boundingRect(contours[best]);

    // to ensure the box is within the image 
    box &= cv::Rect(0,0,img.cols,img.rows);

    roi = img(box).clone();
    return true;
}

