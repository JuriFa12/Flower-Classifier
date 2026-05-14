#include "datasetReader.hpp"
/////MAIN CREATOR JURI FARRUKU

//Used to read all img in one of the directories of the dataset
std::vector< cv::String > readDatasetImage( cv::String img_directory )
{

    //img_directory will contain the path to a directory with photos of a coin (e.g. ../dataset/images/2_CENT/*.)

    std::vector< cv::String > files;  //Here will be saved paths of find files (each image in the directory)

    cv::glob( img_directory, files, false); //Reads all files in the given directory


    return files; //return vector of strings, each string is an image in the directory

}


cv::Mat resizeImage ( cv::Mat img )
{
    int targetSize = 600;  // o 600
    
    // Controlla se l'immagine è già più piccola o uguale
    if ( img.cols <= targetSize && img.rows <= targetSize ) 
    {
        // È già piccola. Ritorna un CLONE.
        return img.clone();
    }

    // L'immagine è troppo grande e deve essere ridimensionata
    float scale = targetSize / (float)std::max( img.cols, img.rows );
    
    // Crea una *nuova* matrice di output
    cv::Mat resized_img; 
    
    // Usa 'img' (l'originale) come INPUT
    // e 'resized_img' (la nuova) come OUTPUT
    cv::resize( img, resized_img, cv::Size(), scale, scale );
    
    // Ritorna la nuova immagine ridimensionata
    return resized_img;
}




// Applica la maschera all'immagine (tutto il resto nero)
cv::Mat applyMask(const cv::Mat& img, const cv::Mat& mask)
{
    cv::Mat result;
    img.copyTo(result, mask);
    return result;
}