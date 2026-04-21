#include <vectordb/vectordb.h>
#include <iostream>
#include <random>
#include <iomanip>
#include <filesystem>

namespace fs = std::filesystem;

vectordb::Vector generate_random_vector(size_t dim, std::mt19937& rng) {
    vectordb::Vector vec(dim);
    std::uniform_real_distribution<float_t> dist(-1.0f, 1.0f);
    for (size_t i = 0; i < dim; ++i) {
        vec[i] = dist(rng);
    }
    return vec;
}

int main() {
    std::cout << "=== Persistence Example ===" << std::endl;
    std::cout << std::endl;
    
    const size_t DIMENSION = 64;
    const size_t NUM_VECTORS = 500;
    const std::string DB_PATH = "test_db.vectordb";
    const std::string INDEX_PATH = "test_db.index";
    
    std::random_device rd;
    std::mt19937 rng(rd());
    
    std::cout << "1. Creating and populating database with HNSW index..." << std::endl;
    
    {
        vectordb::DatabaseConfig config;
        config.dimension = DIMENSION;
        config.index_type = vectordb::IndexType::HNSW;
        
        vectordb::HNSWConfig hnsw_config;
        hnsw_config.M = 16;
        hnsw_config.ef_construction = 100;
        config.hnsw_config = hnsw_config;
        
        vectordb::VectorDatabase db(config);
        
        vectordb::Vectors vectors;
        vectors.reserve(NUM_VECTORS);
        
        for (size_t i = 0; i < NUM_VECTORS; ++i) {
            vectors.push_back(generate_random_vector(DIMENSION, rng));
        }
        
        vectordb::IDList ids = db.insert_batch(vectors);
        std::cout << "   Inserted " << ids.size() << " vectors" << std::endl;
        std::cout << "   Database size: " << db.size() << std::endl;
        
        std::cout << std::endl;
        std::cout << "2. Saving database to disk..." << std::endl;
        
        bool saved = db.save(DB_PATH);
        std::cout << "   Saved to '" << DB_PATH << "': " << (saved ? "success" : "failed") << std::endl;
        
        if (saved) {
            try {
                auto db_file_size = fs::file_size(DB_PATH);
                auto index_file_size = fs::file_size(DB_PATH + ".index");
                std::cout << "   Database file size: " << db_file_size << " bytes" << std::endl;
                std::cout << "   Index file size:    " << index_file_size << " bytes" << std::endl;
            } catch (const fs::filesystem_error& e) {
                std::cout << "   Error getting file sizes: " << e.what() << std::endl;
            }
        }
        
        vectordb::Vector query = generate_random_vector(DIMENSION, rng);
        vectordb::SearchResults original_results = db.search(query, 5);
        
        std::cout << std::endl;
        std::cout << "3. Before saving - Top 5 results for random query:" << std::endl;
        std::cout << "   " << std::setw(8) << "ID" << std::setw(20) << "Distance" << std::endl;
        std::cout << "   " << std::string(28, '-') << std::endl;
        for (const auto& result : original_results) {
            std::cout << "   " << std::setw(8) << result.id 
                      << std::setw(20) << std::fixed << std::setprecision(6) << result.distance 
                      << std::endl;
        }
    }
    
    std::cout << std::endl;
    std::cout << "4. Loading database from disk..." << std::endl;
    
    {
        vectordb::VectorDatabase loaded_db;
        bool loaded = loaded_db.load(DB_PATH);
        std::cout << "   Loaded from '" << DB_PATH << "': " << (loaded ? "success" : "failed") << std::endl;
        
        if (loaded) {
            std::cout << std::endl;
            std::cout << "5. Database statistics after loading:" << std::endl;
            std::cout << "   Dimension:    " << loaded_db.dim() << std::endl;
            std::cout << "   Size:         " << loaded_db.size() << std::endl;
            std::cout << "   Index type:   " 
                      << (loaded_db.index_type() == vectordb::IndexType::BRUTE_FORCE ? "BruteForce" : "HNSW") 
                      << std::endl;
            std::cout << "   Empty:        " << (loaded_db.empty() ? "yes" : "no") << std::endl;
            
            std::cout << std::endl;
            std::cout << "6. Verifying data integrity with a new query..." << std::endl;
            
            vectordb::Vector query = generate_random_vector(DIMENSION, rng);
            vectordb::SearchResults loaded_results = loaded_db.search(query, 5);
            
            std::cout << "   After loading - Top 5 results:" << std::endl;
            std::cout << "   " << std::setw(8) << "ID" << std::setw(20) << "Distance" << std::endl;
            std::cout << "   " << std::string(28, '-') << std::endl;
            for (const auto& result : loaded_results) {
                std::cout << "   " << std::setw(8) << result.id 
                          << std::setw(20) << std::fixed << std::setprecision(6) << result.distance 
                          << std::endl;
            }
            
            std::cout << std::endl;
            std::cout << "7. Testing index only save/load..." << std::endl;
            
            bool index_saved = loaded_db.save_index(INDEX_PATH);
            std::cout << "   Index saved to '" << INDEX_PATH << "': " << (index_saved ? "success" : "failed") << std::endl;
            
            loaded_db.clear();
            std::cout << "   Database cleared. Size: " << loaded_db.size() << std::endl;
        }
    }
    
    std::cout << std::endl;
    std::cout << "8. Cleaning up test files..." << std::endl;
    
    try {
        if (fs::exists(DB_PATH)) {
            fs::remove(DB_PATH);
            std::cout << "   Removed: " << DB_PATH << std::endl;
        }
        if (fs::exists(DB_PATH + ".index")) {
            fs::remove(DB_PATH + ".index");
            std::cout << "   Removed: " << DB_PATH + ".index" << std::endl;
        }
        if (fs::exists(INDEX_PATH)) {
            fs::remove(INDEX_PATH);
            std::cout << "   Removed: " << INDEX_PATH << std::endl;
        }
    } catch (const fs::filesystem_error& e) {
        std::cout << "   Error cleaning up: " << e.what() << std::endl;
    }
    
    std::cout << std::endl;
    std::cout << "=== Persistence Example Complete ===" << std::endl;
    
    return 0;
}
