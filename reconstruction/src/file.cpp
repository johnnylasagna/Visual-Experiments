#include "../include/mlp.hpp"
#include "../include/activations.hpp"
#include "../include/image.hpp"

#define STB_IMAGE_IMPLEMENTATION
#include <stb/stb_image.h>

#include <iostream>
#include <string>
#include <vector>
#include <algorithm>
#include <cmath>
#include <random>
#include <filesystem>

// ipad
// .\bin\example.exe --image .\images\download.jpg --outdir wallpaper --epochs 10 --rate 0.1

// wallpaper
// .\bin\example.exe --image .\images\download.jpg --outdir wallpaper --epochs 10 --rate 0.01 --params parameters/wallpaper.txt                      

// crayon
// .\bin\example.exe --image .\images\test.png --outdir wallpaper --epochs 10 --rate 0.01 --fourier 6 --shuffle

int main(int argc, char *argv[]) {
	// Default Parameters
	std::string imagePath = "image.jpg";
	std::string params = "parameters/exact.txt";
	std::string outDir = ".";
	bool shuffle = false;
	int fourierL = 0;
	int epochs = 10;
	double rate = 0.01;

	// Command line argument parsing
	for (int i = 1; i < argc; ++i) {
		std::string arg = argv[i];
		if (arg == "--image" && i + 1 < argc) {
			imagePath = argv[++i];
		} else if (arg == "--outdir" && i + 1 < argc) {
			outDir = argv[++i];
		} else if (arg == "--epochs" && i + 1 < argc) {
			epochs = std::stoi(argv[++i]);
		} else if (arg == "--fourier" && i + 1 < argc) {
			fourierL = std::stoi(argv[++i]);
		} else if (arg == "--shuffle") {
			shuffle = true;
		} else if (arg == "--rate" && i + 1 < argc) {
			rate = std::stod(argv[++i]);
		} else if (arg == "--params" && i + 1 < argc) {
			params = argv[++i];
		}
	}

	// Creating output directory
	namespace fs = std::filesystem;

	try {
		fs::create_directories(outDir);
	} catch (const fs::filesystem_error &e) {
		std::cerr << "Failed to create output directory: " << e.what() << '\n';
		return -1;
	}

	// Printing out configuration
	std::cout << "--- Configuration ---\n";
	std::cout << "Image: " << imagePath << "\n";
	std::cout << "Output Dir: " << outDir << "\n";
	std::cout << "Epochs: " << epochs << "\n";
	std::cout << "Fourier Bands: " << fourierL << "\n";
	std::cout << "Shuffle Data: " << (shuffle ? "Yes" : "No") << "\n";
	std::cout << "Learning Rate: " << rate << "\n";
	std::cout << "Parameters file: " << params << "\n";
	std::cout << "---------------------\n";

	// Loading image to train on
	int width, height, channels;
	unsigned char *img = stbi_load(imagePath.c_str(), &width, &height, &channels, 3);
	if (!img) {
		std::cerr << "Failed to load image: " << imagePath << "\n";
		return -1;
	}

	// Generating training data
	ImagePlayground::TrainingData trainingData = ImagePlayground::createTrainingData(width, height, fourierL, img);
	ImagePlayground::TrainingData evaluationData = trainingData;

	// Create network
	int input_dim = ImagePlayground::calculateInputDimension(fourierL);
	std::random_device rd;
	std::mt19937 g(rd());

	ImagePlayground::MultiLayerPerceptron network(input_dim, 3, rate);
	network.set_layers_from_file(params);
	network.print_network();

	// Creating buffer for output image
	std::vector<unsigned char> outputImg(width * height * 3);

	// Training
	for (int e = 0; e < epochs; e++) {
		std::cout << "Training Epoch " << e + 1 << "/" << epochs << "...\n";

		double loss = ImagePlayground::modelWithLoss(width, height, g, network, trainingData, evaluationData, shuffle, outputImg);

		std::cout << "Epoch " << e + 1 << " Loss (MSE): " << loss << "\n";

		ImagePlayground::saveOutput(outDir, e, width, height, outputImg);
	}

	stbi_image_free(img);
	return 0;
}
