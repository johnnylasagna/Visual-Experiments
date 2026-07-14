#include "../include/mlp.hpp"
#include "../include/activations.hpp"
#include "../include/image.hpp"

#define STB_IMAGE_IMPLEMENTATION
#include <stb/stb_image.h>

#include <raylib.h>

#include <iostream>
#include <string>
#include <vector>
#include <algorithm>
#include <cmath>
#include <random>
#include <filesystem>
#include <thread>
#include <mutex>
#include <atomic>

int main(int argc, char *argv[]) {
	std::string image_path = "image.jpg";
	std::string params = "parameters/exact.txt";
	bool shuffle = false;
	int fourierL = 0;
	int epochs = 10;
	double rate = 0.01;

	for (int i = 1; i < argc; ++i) {
		std::string arg = argv[i];
		if (arg == "--image" && i + 1 < argc) {
			image_path = argv[++i];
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

	std::cout << "--- Configuration ---\n";
	std::cout << "Image: " << image_path << "\n";
	std::cout << "Fourier Bands: " << fourierL << "\n";
	std::cout << "Shuffle Data: " << (shuffle ? "Yes" : "No") << "\n";
	std::cout << "---------------------\n";

	int width, height, channels;
	unsigned char *img = stbi_load(image_path.c_str(), &width, &height, &channels, 3);
	if (!img) {
		std::cerr << "Failed to load image: " << image_path << "\n";
		return -1;
	}

	int input_dim = (fourierL > 0) ? (2 + 4 * fourierL) : 2;

	ImagePlayground::ModelData modelData = ImagePlayground::createModelData(height, width, fourierL, img);

	std::random_device rd;
	std::mt19937 g(rd());

	ImagePlayground::MultiLayerPerceptron network(input_dim, 3, rate);
	network.set_layers_from_file(params);
	network.print_network();

	InitWindow(2 * width, height, "Reconstruction");
	SetTargetFPS(120);

	std::vector<Color> frameBuffer(width * height, BLACK);
	std::mutex frameBufferMutex;

	std::atomic<bool> dirty = false;

	std::thread t(ImagePlayground::modelLive, shuffle, std::ref(modelData), std::ref(g), std::ref(network), width, height,
	              std::ref(frameBuffer), std::ref(frameBufferMutex), std::ref(dirty));

	Image predictedImage = {
	    .data = frameBuffer.data(), .width = width, .height = height, .mipmaps = 1, .format = PIXELFORMAT_UNCOMPRESSED_R8G8B8A8};
	Texture2D texture = LoadTextureFromImage(predictedImage);

	Texture2D originalTexture = LoadTexture(image_path.c_str());

	while (!WindowShouldClose()) {
		if (dirty.exchange(false)) {
			std::lock_guard<std::mutex> lock(frameBufferMutex);
			UpdateTexture(texture, frameBuffer.data());
		}

		BeginDrawing();

		DrawTexture(originalTexture, 0, 0, WHITE);
		DrawTexture(texture, width, 0, WHITE);

		EndDrawing();
	}

	t.detach();

	UnloadTexture(texture);

	CloseWindow();

	stbi_image_free(img);

	network.save_parameters("./models/model.txt");

	return 0;
}