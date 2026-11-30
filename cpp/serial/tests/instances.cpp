#include <gtest/gtest.h>

#include <iostream>
#include <fstream>
#include <sstream>
#include <string>

#include "matFact.h"

static std::string instancePath(const std::string &fileName, const char *extension) {
    return std::string(INSTANCES_DIR) + "/" + fileName + extension;
}

TEST(matFact, smallInstance) {
    std::string fileName = "inst0";
    std::string outputFileName = instancePath(fileName, ".out");
    std::string inputFileName = instancePath(fileName, ".in");

    std::stringstream fileBuffer;
    std::string fileOutput;

    std::stringstream buffer;
    std::string output;

    std::ifstream file(outputFileName);
    fileBuffer << file.rdbuf();
    fileOutput = fileBuffer.str();
    file.close();

    std::streambuf *sbuf = std::cout.rdbuf();
    std::cout.rdbuf(buffer.rdbuf());
    matFact(inputFileName);
    output = buffer.str();
    std::cout.rdbuf(sbuf);

//    std::cout << fileOutput << std::endl;
//    std::cout << output << std::endl;s
    EXPECT_EQ(output, fileOutput);
}

TEST(matFact, largeInstance) {
    std::string fileName = "inst30-40-10-2-10";
    std::string outputFileName = instancePath(fileName, ".out");
    std::string inputFileName = instancePath(fileName, ".in");

    std::stringstream fileBuffer;
    std::string fileOutput;

    std::stringstream buffer;
    std::string output;

    std::ifstream file(outputFileName);
    fileBuffer << file.rdbuf();
    fileOutput = fileBuffer.str();
    file.close();

    std::streambuf *sbuf = std::cout.rdbuf();
    std::cout.rdbuf(buffer.rdbuf());
    matFact(inputFileName);
    output = buffer.str();
    std::cout.rdbuf(sbuf);

//    std::cout << fileOutput << std::endl;
//    std::cout << output << std::endl;
    EXPECT_EQ(output, fileOutput);
}