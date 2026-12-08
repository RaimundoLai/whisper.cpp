# TODO: should not use this
if (WIN32)
    add_compile_definitions(_CRT_SECURE_NO_WARNINGS _USE_MATH_DEFINES NOMINMAX)

    if (BUILD_SHARED_LIBS)
        set(CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS ON)
    endif()
endif()

if (MSVC)
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/bigobj>)
    add_compile_options($<$<COMPILE_LANGUAGE:C>:/bigobj>)
endif()


if (WHISPER_ALL_WARNINGS)
    if (NOT MSVC)
        list(APPEND WARNING_FLAGS -Wall -Wextra -Wpedantic -Wcast-qual -Wno-unused-function)
        list(APPEND C_FLAGS       -Wshadow -Wstrict-prototypes -Wpointer-arith -Wmissing-prototypes
                                  -Werror=implicit-int -Werror=implicit-function-declaration)
        list(APPEND CXX_FLAGS     -Wmissing-declarations -Wmissing-noreturn)

        list(APPEND C_FLAGS   ${WARNING_FLAGS})
        list(APPEND CXX_FLAGS ${WARNING_FLAGS})

        add_compile_options("$<$<COMPILE_LANGUAGE:C>:${C_FLAGS}>"
                            "$<$<COMPILE_LANGUAGE:CXX>:${CXX_FLAGS}>")
    else()
        # todo : msvc
        set(C_FLAGS   "")
        set(CXX_FLAGS "")
    endif()
endif()

if (WHISPER_COREML)
    find_library(FOUNDATION_FRAMEWORK Foundation)
    find_library(COREML_FRAMEWORK CoreML)

    if (COREML_FRAMEWORK)
        message(STATUS "CoreML framework found")

        set(WHISPER_EXTRA_FLAGS ${WHISPER_EXTRA_FLAGS} -DWHISPER_USE_COREML)
    else()
        message(FATAL_ERROR "CoreML framework not found")
    endif()

    if (WHISPER_COREML_ALLOW_FALLBACK)
        set(WHISPER_EXTRA_FLAGS ${WHISPER_EXTRA_FLAGS} -DWHISPER_COREML_ALLOW_FALLBACK)
    endif()
endif()

if (WHISPER_OPENVINO)
    find_package(OpenVINO REQUIRED COMPONENTS Runtime)
endif()

#
# libraries
#

# whisper.coreml

if (WHISPER_COREML)
    set(TARGET whisper.coreml)

    add_library(${TARGET}
        coreml/whisper-compat.m
        coreml/whisper-encoder.h
        coreml/whisper-encoder.mm
        coreml/whisper-encoder-impl.h
        coreml/whisper-encoder-impl.m
        )

    include(DefaultTargetOptions)

    target_include_directories(${TARGET} PUBLIC
        .
        )

    target_link_libraries(${TARGET} PRIVATE ${FOUNDATION_FRAMEWORK} ${COREML_FRAMEWORK})

    set_target_properties(${TARGET} PROPERTIES
        COMPILE_FLAGS "-fobjc-arc"
        XCODE_ATTRIBUTE_CLANG_ENABLE_OBJC_ARC YES
        )

    set_target_properties(${TARGET} PROPERTIES FOLDER "libs")
    install(TARGETS ${TARGET} LIBRARY)
endif()

if (WHISPER_OPENVINO)
    set(TARGET whisper.openvino)

    add_library(${TARGET} OBJECT
        openvino/whisper-openvino-encoder.h
        openvino/whisper-openvino-encoder.cpp
        )

    target_include_directories(${TARGET} PUBLIC
        .
        )

    set_property(TARGET ${TARGET} PROPERTY POSITION_INDEPENDENT_CODE ON)
    set(WHISPER_EXTRA_FLAGS ${WHISPER_EXTRA_FLAGS} -DWHISPER_USE_OPENVINO)

    target_link_libraries(${TARGET} PRIVATE ggml openvino::runtime)
    set_target_properties(${TARGET} PROPERTIES FOLDER "libs")
endif()

# sense-voice sources (from SenseVoice.cpp submodule)
set(SENSE_VOICE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../third-party/SenseVoice.cpp/sense-voice/csrc)
set(SENSE_VOICE_SOURCES
    ${SENSE_VOICE_DIR}/common.cc
    ${SENSE_VOICE_DIR}/sense-voice.cc
    ${SENSE_VOICE_DIR}/sense-voice-encoder.cc
    ${SENSE_VOICE_DIR}/sense-voice-decoder.cc
    ${SENSE_VOICE_DIR}/sense-voice-frontend.cc
    ${SENSE_VOICE_DIR}/silero-vad.cc
    ${SENSE_VOICE_DIR}/fftsg.cc
)

# qwen3-asr sources (from qwen3-asr-cpp)
set(QWEN3_ASR_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../third-party/qwen3-asr-cpp)
set(QWEN3_ASR_SOURCES
    ${QWEN3_ASR_DIR}/mel_spectrogram.cpp
    ${QWEN3_ASR_DIR}/gguf_loader.cpp
    ${QWEN3_ASR_DIR}/audio_encoder.cpp
    ${QWEN3_ASR_DIR}/text_decoder.cpp
    ${QWEN3_ASR_DIR}/audio_injection.cpp
    ${QWEN3_ASR_DIR}/qwen3_asr.cpp
    ${QWEN3_ASR_DIR}/forced_aligner.cpp
)

set(CRISPASR_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../third-party/CrispASR)
set(CRISP_AUDIO_DIR ${CRISPASR_DIR}/crisp_audio)

file(GLOB CRISPASR_SOURCES 
    "${CRISPASR_DIR}/src/*.cpp" 
    "${CRISPASR_DIR}/src/*.c"
    "${CRISPASR_DIR}/src/*.cc"
)
file(GLOB CRISPASR_CORE_SOURCES
    "${CRISPASR_DIR}/src/core/*.cpp"
)
# Zonos3 TTS lives in its own subdirectory since CrispASR 0.8.5x.
file(GLOB CRISPASR_ZONOS3_SOURCES
    "${CRISPASR_DIR}/src/zonos3/*.cpp"
)
set(CRISPASR_RNNOISE_SOURCES
    "${CRISPASR_DIR}/src/rnnoise/denoise.c"
    "${CRISPASR_DIR}/src/rnnoise/rnn.c"
    "${CRISPASR_DIR}/src/rnnoise/rnn_data.c"
    "${CRISPASR_DIR}/src/rnnoise/pitch.c"
    "${CRISPASR_DIR}/src/rnnoise/celt_lpc.c"
    "${CRISPASR_DIR}/src/rnnoise/kiss_fft.c"
)
set(CRISP_AUDIO_SOURCES
    "${CRISP_AUDIO_DIR}/src/audio_tower.cpp"
)
file(GLOB_RECURSE GLINT_SOURCES
    "${CRISPASR_DIR}/glint/src/*.cpp"
    "${CRISPASR_DIR}/glint/src/*.c"
)
set(CRISPASR_C2PA_SOURCES
    "${CRISPASR_DIR}/third_party/c2pa-audio/src/c2pa_native.cpp"
    "${CRISPASR_DIR}/third_party/c2pa-audio/third_party/uecc/uECC.c"
)
file(GLOB_RECURSE WEBRTC_VAD_SOURCES
    "${CRISPASR_DIR}/third_party/webrtc/*.c"
    "${CRISPASR_DIR}/third_party/webrtc/*.cpp"
)
list(APPEND CRISPASR_SOURCES ${CRISPASR_CORE_SOURCES})
list(APPEND CRISPASR_SOURCES ${CRISPASR_ZONOS3_SOURCES})
# Its vendored json.hpp / pocketfft headers stay private to these sources so
# they cannot shadow headers used by the rest of the whisper target.
set_source_files_properties(${CRISPASR_ZONOS3_SOURCES} "${CRISPASR_DIR}/src/zonos3_tts.cpp"
    PROPERTIES INCLUDE_DIRECTORIES "${CRISPASR_DIR}/src/zonos3;${CRISPASR_DIR}/src/zonos3/vendor")
if (NOT MSVC)
    list(APPEND CRISPASR_SOURCES ${CRISPASR_RNNOISE_SOURCES})
else()
    # CrispASR disables its RNNoise backend on MSVC because the vendored
    # C99 sources use variable-length arrays, which MSVC does not support.
    list(REMOVE_ITEM CRISPASR_SOURCES "${CRISPASR_DIR}/src/crispasr_enhance.cpp")
endif()
list(APPEND CRISPASR_SOURCES ${CRISP_AUDIO_SOURCES})
list(APPEND CRISPASR_SOURCES ${GLINT_SOURCES})
list(APPEND CRISPASR_SOURCES ${CRISPASR_C2PA_SOURCES})
list(APPEND CRISPASR_SOURCES ${WEBRTC_VAD_SOURCES})
list(REMOVE_ITEM CRISPASR_SOURCES "${CRISPASR_DIR}/src/crispasr.cpp" "${CRISPASR_DIR}/src/chat.cpp" "${CRISPASR_DIR}/src/wav2vec2-ggml-debug.cpp" "${CRISPASR_DIR}/src/miniaudio_libopus.c")
# Match CrispASR's optional ONNX build; this addon does not link ONNX Runtime.
list(REMOVE_ITEM CRISPASR_SOURCES "${CRISPASR_DIR}/src/moonshine_onnx.cpp")

if (MSVC)
    # CrispASR 0.8.38 still uses shared_ptr::unique() in this translation
    # unit. Compile it as C++17 while the rest of whisper remains C++20;
    # MSVC removed that member from its C++20 library mode.
    set_source_files_properties("${CRISPASR_DIR}/src/firered_asr.cpp"
        PROPERTIES COMPILE_OPTIONS "/std:c++17")
endif()

# Add CoreML support for SenseVoice when WHISPER_COREML is enabled
if (WHISPER_COREML)
    set(SENSE_VOICE_COREML_SOURCE ${SENSE_VOICE_DIR}/coreml/sense-voice-encoder.mm)
    list(APPEND SENSE_VOICE_SOURCES ${SENSE_VOICE_COREML_SOURCE})
    set_source_files_properties(${SENSE_VOICE_COREML_SOURCE} PROPERTIES COMPILE_FLAGS "-fobjc-arc")
    set(SENSE_VOICE_COREML ON)
    add_compile_definitions(SENSE_VOICE_USE_COREML)
endif()

# whisper

add_library(whisper
            ../include/whisper.h
            whisper-arch.h
            whisper.cpp
            ${SENSE_VOICE_SOURCES}
            ${QWEN3_ASR_SOURCES}
            ${CRISPASR_SOURCES}
            )

add_library(parakeet
            ../include/parakeet.h
            parakeet-arch.h
            parakeet.cpp
            )

target_include_directories(parakeet PUBLIC . ../include)
target_compile_features   (parakeet PUBLIC cxx_std_11)
target_link_libraries(parakeet PUBLIC ggml Threads::Threads)

# Set the version numbers
set_target_properties(whisper PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION ${SOVERSION}
)

set_target_properties(parakeet PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION ${SOVERSION}
)

target_include_directories(whisper PUBLIC
    .
    ../include
    ${SENSE_VOICE_DIR}
    ${QWEN3_ASR_DIR}
    ${CRISPASR_DIR}/include
    ${CRISPASR_DIR}/src
    ${CRISPASR_DIR}/glint/include
    ${CRISPASR_DIR}/glint/src
    ${CRISPASR_DIR}/third_party
    ${CRISPASR_DIR}/third_party/c2pa-audio/src
    ${CRISPASR_DIR}/third_party/c2pa-audio/third_party/uecc
    ${CRISP_AUDIO_DIR}/include
    ../ggml/src
)
target_compile_features   (whisper PUBLIC cxx_std_20) # don't bump

if (CMAKE_CXX_BYTE_ORDER STREQUAL "BIG_ENDIAN")
    set(WHISPER_EXTRA_FLAGS ${WHISPER_EXTRA_FLAGS} -DWHISPER_BIG_ENDIAN)
    set(PARAKEET_EXTRA_FLAGS ${PARAKEET_EXTRA_FLAGS} -DPARAKEET_BIG_ENDIAN)
endif()

if (WHISPER_EXTRA_FLAGS)
    target_compile_options(whisper PRIVATE ${WHISPER_EXTRA_FLAGS})
endif()

if (PARAKEET_EXTRA_FLAGS)
    target_compile_options(parakeet PRIVATE ${PARAKEET_EXTRA_FLAGS})
endif()

find_package(Threads REQUIRED)
target_link_libraries(whisper PUBLIC ggml Threads::Threads)

# Index-Echo uses CrispASR's private llama.cpp decoder. Build the same
# private static core against this project's ggml targets, then keep its
# headers and link dependency private to whisper.
include("${CMAKE_CURRENT_SOURCE_DIR}/../cmake/CrispASRLlama.cmake")
crispasr_add_llama_core(whisper "${CRISPASR_DIR}")

# Link Accelerate framework on Apple for qwen3-asr mel spectrogram
if(APPLE)
    target_link_libraries(whisper PRIVATE "-framework Accelerate" "-framework AudioToolbox" "-framework CoreFoundation")
endif()

if(NOT WIN32)
    target_compile_definitions(whisper PRIVATE WEBRTC_POSIX)
endif()

# Add tokenizers-cpp for SenseVoice support
set(TOKENIZERS_CPP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../third-party/tokenizers-cpp")
if(EXISTS "${TOKENIZERS_CPP_DIR}/CMakeLists.txt")
    if (NOT TARGET tokenizers_cpp)
        set(CMAKE_POLICY_VERSION_MINIMUM "3.5")
        add_subdirectory("${TOKENIZERS_CPP_DIR}" tokenizers_cpp)
    endif()
    target_link_libraries(whisper PUBLIC tokenizers_cpp)
    target_compile_definitions(whisper PRIVATE HAVE_TOKENIZERS_CPP)
endif()


if (WHISPER_COREML)
    target_link_libraries(whisper PRIVATE whisper.coreml)
    # Ensure frameworks are linked for SenseVoice mm files included in whisper target
    find_library(FOUNDATION_FRAMEWORK Foundation)
    find_library(COREML_FRAMEWORK CoreML)
    target_link_libraries(whisper PRIVATE ${FOUNDATION_FRAMEWORK} ${COREML_FRAMEWORK})
    add_definitions(-DSENSE_VOICE_USE_COREML)
endif()

if (WHISPER_OPENVINO)
    target_link_libraries(whisper PRIVATE whisper.openvino)
endif()

if (WHISPER_MKL)
    target_link_libraries(whisper PRIVATE MKL::MKL)
endif()

if (BUILD_SHARED_LIBS)
    set_target_properties(whisper PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(whisper PRIVATE WHISPER_SHARED WHISPER_BUILD)

    set_target_properties(parakeet PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(parakeet PRIVATE PARAKEET_SHARED PARAKEET_BUILD)
endif()
