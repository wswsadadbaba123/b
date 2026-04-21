#include <vectordb/vectordb.h>
#include <iostream>
#include <random>
#include <iomanip>
#include <chrono>

vectordb::Vector generate_random_vector(size_t dim, std::mt19937& rng) {
    vectordb::Vector vec(dim);
    std::uniform_real_distribution<float_t> dist(-1.0f, 1.0f);
    for (size_t i = 0; i < dim; ++i) {
        vec[i] = dist(rng);
    }
    return vec;
}

int main() {
    std::cout << "=== HNSW Index Example ===" << std::endl;
    std::cout << std::endl;
    
    const size_t DIMENSION = 128;
    const size_t NUM_VECTORS = 10000;
    const size_t TOP_K = 10;
    const size_t NUM_QUERIES = 100;
    
    std::random_device rd;
    std::mt19937 rng(rd());
    
    vectordb::HNSWConfig hnsw_config;
    hnsw_config.M = 16;
    hnsw_config.ef_construction = 200;
    hnsw_config.ef_search = 50;
    
    vectordb::DatabaseConfig config;
    config.dimension = DIMENSION;
    config.index_type = vectordb::IndexType::HNSW;
    config.hnsw_config = hnsw_config;
    
    vectordb::VectorDatabase db(config);
    
    std::cout << "1. Generating " << NUM_VECTORS << " random vectors..." << std::endl;
    
    vectordb::Vectors vectors;
    vectors.reserve(NUM_VECTORS);
    
    for (size_t i = 0; i < NUM_VECTORS; ++i) {
        vectors.push_back(generate_random_vector(DIMENSION, rng));
    }
    
    std::cout << "2. Inserting vectors into HNSW index..." << std::endl;
    
    auto start = std::chrono::high_resolution_clock::now();
    vectordb::IDList ids = db.insert_batch(vectors);
    auto end = std::chrono::high_resolution_clock::now();
    
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
    std::cout << "   Inserted " << ids.size() << " vectors in " << duration << " ms" << std::endl;
    std::cout << "   Insertion rate: " << (NUM_VECTORS * 1000.0 / duration) << " vectors/sec" << std::endl;
    std::cout << std::endl;
    
    std::cout << "3. Generating " << NUM_QUERIES << " query vectors..." << std::endl;
    
    vectordb::Vectors queries;
    queries.reserve(NUM_QUERIES);
    
    for (size_t i = 0; i < NUM_QUERIES; ++i) {
        queries.push_back(generate_random_vector(DIMENSION, rng));
    }
    
    std::cout << "4. Performing " << NUM_QUERIES << " Top-" << TOP_K << " searches with HNSW..." << std::endl;
    
    start = std::chrono::high_resolution_clock::now();
    for (const auto& query : queries) {
        vectordb::SearchResults results = db.search(query, TOP_K);
    }
    end = std::chrono::high_resolution_clock::now();
    
    duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
    std::cout << "   HNSW search time: " << duration << " ms" << std::endl;
    std::cout << "   Search rate: " << (NUM_QUERIES * 1000.0 / duration) << " queries/sec" << std::endl;
    std::cout << std::endl;
    
    std::cout << "5. Single query example:" << std::endl;
    
    vectordb::Vector query = generate_random_vector(DIMENSION, rng);
    vectordb::SearchResults results = db.search(query, TOP_K);
    
    std::cout << "   Top " << TOP_K << " results:" << std::endl;
    std::cout << "   " << std::setw(8) << "Rank" 
              << std::setw(10) << "ID" 
              << std::setw(20) << "Distance" << std::endl;
    std::cout << "   " << std::string(38, '-') << std::endl;
    
    for (size_t i = 0; i < results.size(); ++i) {
        std::cout << "   " << std::setw(8) << (i + 1) 
                  << std::setw(10) << results[i].id 
                  << std::setw(20) << std::fixed << std::setprecision(6) << results[i].distance 
                  << std::endl;
    }
    std::cout << std::endl;
    
    std::cout << "6. Comparing with Brute-Force search (ground truth)..." << std::endl;
    
    db.rebuild_index(vectordb::IndexType::BRUTE_FORCE);
    
    start = std::chrono::high_resolution_clock::now();
    vectordb::SearchResults bf_results = db.search(query, TOP_K);
    end = std::chrono::high_resolution_clock::now();
    
    auto bf_duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
    
    std::cout << "   HNSW time:    " << duration << " ms" << std::endl;
    std::cout << "   Brute-Force:  " << bf_duration << " ms" << std::endl;
    std::cout << "   Speedup:      " << (bf_duration * 1.0 / duration) << "x" << std::endl;
    std::cout << std::endl;
    
    std::cout << "   Top-1 results comparison:" << std::endl;
    if (results.size() > 0 && bf_results.size() > 0) {
        std::cout << "   HNSW:      ID=" << results[0].id << ", distance=" << results[0].distance << std::endl;
        std::cout << "   BruteForce: ID=" << bf_results[0].id << ", distance=" << bf_results[0].distance << std::endl;
        
        std::unordered_set<vectordb::idx_t> hnsw_topk;
        for (const auto& r : results) hnsw_topk.insert(r.id);
        
        size_t hits = 0;
        for (const auto& r : bf_results) {
            if (hnsw_topk.count(r.id)) hits++;
        }
        std::cout << "   Recall@" << TOP_K << ": " << (hits * 1.0 / TOP_K) << std::endl;
    }
    std::cout << std::endl;
    
    std::cout << "7. Database statistics:" << std::endl;
    std::cout << "   Dimension:    " << db.dim() << std::endl;
    std::cout << "   Size:         " << db.size() << std::endl;
    std::cout << "   Index type:   " << (db.index_type() == vectordb::IndexType::BRUTE_FORCE ? "BruteForce" : "HNSW") << std::endl;
    std::cout << std::endl;
    
    std::cout << "=== HNSW Example Complete ===" << std::endl;
    
    return 0;
}
