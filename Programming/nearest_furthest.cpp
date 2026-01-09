#include <iostream>
#include <vector>
#include <cmath>
#include <string>
#include <fstream>
#include <random>
#include <limits>
#include <chrono>
#include <sstream>
#include <algorithm>
#include <omp.h>

// Using double precision as coordinates are 0.0 to 1.0
struct Point {
    double x;
    double y;
};

// Standard Euclidean Distance
double getDistanceStandard(const Point& p1, const Point& p2) {
    double dx = p1.x - p2.x;
    double dy = p1.y - p2.y;
    return std::sqrt(dx * dx + dy * dy);
}

// Wraparound Distance
double getDistanceWraparound(const Point& p1, const Point& p2) {
    double dx = std::abs(p1.x - p2.x);
    if (dx > 0.5) dx = 1.0 - dx;

    double dy = std::abs(p1.y - p2.y);
    if (dy > 0.5) dy = 1.0 - dy;

    return std::sqrt(dx * dx + dy * dy);
}


// Generate N random points in 1.0x1.0 square 
std::vector<Point> generateRandomPoints(int n) {
    std::vector<Point> points(n);
    std::mt19937 gen(12345); 
    std::uniform_real_distribution<> dis(0.0, 1.0);

    for (int i = 0; i < n; ++i) {
        points[i].x = dis(gen);
        points[i].y = dis(gen);
    }
    std::cout << "Generated " << n << " random points in [0,1] x [0,1].\n";
    return points;
}


// Read CSV 
std::vector<Point> readPointsFromCSV(const std::string& filename) {
    std::vector<Point> points;

    std::ifstream in(filename);
    if (!in.is_open()) {
        std::cerr << "Error: could not open file '" << filename << "'\n";
        return points;
    }

    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;

        for (char &c : line) {
            if (c == ',') c = ' ';
        }

        std::stringstream ss(line);
        double x, y;
        if (ss >> x >> y) {
            points.push_back({x, y});
        }
    }

    std::cout << "Loaded " << points.size()
              << " points from '" << filename << "'.\n";
    return points;
}

//Main Analysis Logic

enum GeometryMode { STANDARD, WRAPAROUND };

// Naive parallel version
void analyzePoints_naive_parallel(const std::vector<Point>& points,
                                  GeometryMode mode,
                                  const std::string& fileNearest,
                                  const std::string& fileFurthest) {

    int n = static_cast<int>(points.size());
    if (n < 2) {
        std::cerr << "Not enough points to analyse.\n";
        return;
    }

    std::vector<double> nearest_dists(n);
    std::vector<double> furthest_dists(n);

    double total_nearest  = 0.0;
    double total_furthest = 0.0;

    auto start_time = std::chrono::high_resolution_clock::now();

    #pragma omp parallel for schedule(static) reduction(+:total_nearest, total_furthest)
    for (int i = 0; i < n; ++i) {
        double min_d = std::numeric_limits<double>::max();
        double max_d = 0.0;

        for (int j = 0; j < n; ++j) {
            if (i == j) continue;

            double d = (mode == STANDARD)
                       ? getDistanceStandard(points[i], points[j])
                       : getDistanceWraparound(points[i], points[j]);

            if (d < min_d) min_d = d;
            if (d > max_d) max_d = d;
        }

        nearest_dists[i]  = min_d;
        furthest_dists[i] = max_d;

        total_nearest  += min_d;
        total_furthest += max_d;
    }

    auto end_time = std::chrono::high_resolution_clock::now();
    double elapsed = std::chrono::duration<double>(end_time - start_time).count();

    std::cout << "Naive Parallel Analysis ("
              << (mode == STANDARD ? "Standard" : "Wraparound") << ")\n";
    std::cout << "--------------------------------\n";
    std::cout << "Time taken: " << elapsed << " seconds\n";
    std::cout << "Avg Nearest Distance: " << (total_nearest / n) << "\n";
    std::cout << "Avg Furthest Distance: " << (total_furthest / n) << "\n\n";

    std::ofstream outNear(fileNearest);
    if (outNear.is_open()) {
        for (double d : nearest_dists) outNear << d << "\n";
    }
    outNear.close();

    std::ofstream outFar(fileFurthest);
    if (outFar.is_open()) {
        for (double d : furthest_dists) outFar << d << "\n";
    }
    outFar.close();
}

// Optimised parallel version 
void analyzePoints_once_parallel(const std::vector<Point>& points,
                                 GeometryMode mode,
                                 const std::string& fileNearest,
                                 const std::string& fileFurthest) {

    int n = static_cast<int>(points.size());
    if (n < 2) {
        std::cerr << "Not enough points to analyse.\n";
        return;
    }

    auto start_time = std::chrono::high_resolution_clock::now();

    int num_threads = 1;
    #pragma omp parallel
    {
        #pragma omp single
        num_threads = omp_get_num_threads();
    }

    // One min/max vector per thread to avoid races
    std::vector<std::vector<double>> local_min(
        num_threads,
        std::vector<double>(n, std::numeric_limits<double>::max())
    );
    std::vector<std::vector<double>> local_max(
        num_threads,
        std::vector<double>(n, 0.0)
    );


    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        auto &min_d = local_min[tid];
        auto &max_d = local_max[tid];

        #pragma omp for schedule(static)
        for (int i = 0; i < n; ++i) {
            for (int j = i + 1; j < n; ++j) {
                double d = (mode == STANDARD)
                         ? getDistanceStandard(points[i], points[j])
                         : getDistanceWraparound(points[i], points[j]);

                if (d < min_d[i]) min_d[i] = d;
                if (d > max_d[i]) max_d[i] = d;

                if (d < min_d[j]) min_d[j] = d;
                if (d > max_d[j]) max_d[j] = d;
            }
        }
    }

    // Reduce thread-local min/max into global arrays
    std::vector<double> final_min(n, std::numeric_limits<double>::max());
    std::vector<double> final_max(n, 0.0);

    double total_nearest  = 0.0;
    double total_furthest = 0.0;

    for (int i = 0; i < n; ++i) {
        for (int t = 0; t < num_threads; ++t) {
            final_min[i] = std::min(final_min[i], local_min[t][i]);
            final_max[i] = std::max(final_max[i], local_max[t][i]);
        }
        total_nearest  += final_min[i];
        total_furthest += final_max[i];
    }

    auto end_time = std::chrono::high_resolution_clock::now();
    double elapsed = std::chrono::duration<double>(end_time - start_time).count();

    std::cout << "Optimised Parallel Analysis ("
              << (mode == STANDARD ? "Standard" : "Wraparound") << ")\n";
    std::cout << "--------------------------------\n";
    std::cout << "Time taken: " << elapsed << " seconds\n";
    std::cout << "Avg Nearest Distance: " << (total_nearest / n) << "\n";
    std::cout << "Avg Furthest Distance: " << (total_furthest / n) << "\n\n";

    std::ofstream outNear(fileNearest);
    if (outNear.is_open()) {
        for (double d : final_min) outNear << d << "\n";
    }
    outNear.close();

    std::ofstream outFar(fileFurthest);
    if (outFar.is_open()) {
        for (double d : final_max) outFar << d << "\n";
    }
    outFar.close();
}

int main(int argc, char* argv[]) {

    if (argc < 3) {
        std::cerr << "Usage:\n"
                  << "  " << argv[0] << " random <N> <naive|opt>\n"
                  << "  " << argv[0] << " <csvfile> <naive|opt>\n";
        return 1;
    }

    std::vector<Point> objects;

    std::string modeStr = argv[2];  // "naive" or "opt"
    bool useOptimised = (modeStr == "opt");

    // Initialise objects: random or CSV
    if (std::string(argv[1]) == "random") {
        int n = std::stoi(argv[2]); // Number of random points
        if (argc >= 4) {
            modeStr = argv[3];
            useOptimised = (modeStr == "opt");
        }
        if (n < 2) {
            std::cerr << "Error: need at least 2 points.\n";
            return 1;
        }
        objects = generateRandomPoints(n);
    } else {
        std::string filename = argv[1];
        objects = readPointsFromCSV(filename);
        if (objects.size() < 2) {
            std::cerr << "Error: need at least 2 points from CSV.\n";
            return 1;
        }
    }

    // Run analyses in chosen algorithm variant
    if (!useOptimised) {
        std::cout << "Running NAIVE parallel algorithm.\n\n";

        // Standard geometry
        analyzePoints_naive_parallel(objects, STANDARD,
                                     "nearest_standard.txt",
                                     "furthest_standard.txt");

        // Wraparound geometry
        analyzePoints_naive_parallel(objects, WRAPAROUND,
                                     "nearest_wraparound.txt",
                                     "furthest_wraparound.txt");
    } else {
        std::cout << "Running OPTIMISED once-per-pair parallel algorithm.\n\n";

        // Standard geometry
        analyzePoints_once_parallel(objects, STANDARD,
                                    "nearest_standard.txt",
                                    "furthest_standard.txt");

        // Wraparound geometry
        analyzePoints_once_parallel(objects, WRAPAROUND,
                                    "nearest_wraparound.txt",
                                    "furthest_wraparound.txt");
    }

    return 0;
}


