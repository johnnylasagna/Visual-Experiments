#include "../include/image.hpp"

#define STB_IMAGE_IMPLEMENTATION
#include <stb/stb_image.h>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb/stb_image_write.h>

#include <iostream>

int main(int argc, char *argv[]) {

	if (argc < 2) {
		std::cout << "Usage: sharpen <filename>\n";
	}

	int width, height, channels;

	unsigned char *image = stbi_load(argv[1], &width, &height, &channels, 0);

	std::vector<unsigned char> sharpened(width * height * channels);

	ImagePlayground::sharpen(image, sharpened.data(), width, height, channels);

	stbi_write_png("sharpened.png", width, height, channels, sharpened.data(), width * channels);

	stbi_image_free(image);
}