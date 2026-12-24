set(TARGET llama-ptq1-logits-hash)
add_executable(${TARGET} ptq1-logits-hash.cpp)
target_link_libraries(${TARGET} PRIVATE llama-common llama ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)
