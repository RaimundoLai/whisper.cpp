// model-cache.cpp — Global model instance cache manager implementation
#include "model-cache.h"

#include "whisper.h"
#include "qwen3_asr.h"
#include "forced_aligner.h"
#include "../../third-party/CrispASR/src/parakeet.h"
#include "../../third-party/CrispASR/src/qwen3_tts.h"
#include "sense-voice.h"

struct crispasr_session;
extern "C" {
    void crispasr_session_close(crispasr_session* s);
}

ModelCache& ModelCache::instance() {
    static ModelCache inst;
    return inst;
}

ModelCache::~ModelCache() {
    // Static teardown at process exit: leave the contexts to the OS. Freeing a
    // GPU context here can wait on Metal residency work for minutes, and the
    // Metal device it belongs to may already be torn down by then. Callers
    // that want the memory back call releaseAll() before exiting.
}

std::recursive_mutex& ModelCache::mutex(ModelType t) {
    const int idx = static_cast<int>(t);
    {
        std::unique_lock<std::mutex> lock(pending_mutex_);
        pending_cv_.wait(lock, [this, idx] { return pending_frees_[idx] == 0; });
    }
    return mutexes_[idx];
}

void* ModelCache::acquire(ModelType t, const std::string& path, bool gpu, const std::string& secondary) {
    int idx = static_cast<int>(t);
    void* stale = nullptr;
    {
        std::lock_guard<std::mutex> lock(global_mutex_);

        if (slots_[idx].matches(path, gpu, secondary)) {
            slots_[idx].in_use = true;
            slots_[idx].last_used = std::chrono::steady_clock::now();
            return slots_[idx].ctx;
        }

        stale = takeSlotNoLock(t);
    }
    // Freed outside global_mutex_: a GPU free can wait on Metal for a long time,
    // and the JS thread takes global_mutex_ too (release, checkAutoRelease, getInfo).
    if (stale) {
        freeContext(t, stale);
    }
    return nullptr;
}

void ModelCache::store(ModelType t, void* ctx, const std::string& path, bool gpu,
                      const std::string& secondary, int64_t auto_release_ms) {
    int idx = static_cast<int>(t);
    void* stale = nullptr;
    {
        std::lock_guard<std::mutex> lock(global_mutex_);

        if (slots_[idx].ctx && slots_[idx].ctx != ctx) {
            stale = takeSlotNoLock(t);
        }

        slots_[idx].ctx = ctx;
        slots_[idx].model_path = path;
        slots_[idx].secondary_path = secondary;
        slots_[idx].use_gpu = gpu;
        slots_[idx].in_use = true;
        slots_[idx].auto_release_ms = auto_release_ms;
        slots_[idx].last_used = std::chrono::steady_clock::now();
    }
    if (stale) {
        freeContext(t, stale);
    }
}

void ModelCache::markIdle(ModelType t) {
    int idx = static_cast<int>(t);
    void* ctx = nullptr;
    {
        std::lock_guard<std::mutex> lock(global_mutex_);

        if (slots_[idx].ctx) {
            slots_[idx].in_use = false;
            slots_[idx].last_used = std::chrono::steady_clock::now();

            if (slots_[idx].pending_release) {
                fprintf(stderr, "[ModelCache] Executing deferred release for %s (async)\n", modelTypeToString(t));
                ctx = takeSlotNoLock(t);
                if (ctx) {
                    countPendingFree(t);
                }
            }
        }
    }
    if (ctx) {
        freeDetached(t, ctx);
    }
}

void* ModelCache::takeSlotNoLock(ModelType t) {
    int idx = static_cast<int>(t);
    CacheSlot& slot = slots_[idx];
    if (!slot.ctx) {
        return nullptr;
    }

    if (slot.in_use) {
        fprintf(stderr, "[ModelCache] Deferring release for %s (currently in use)\n", modelTypeToString(t));
        slot.pending_release = true;
        return nullptr;
    }

    void* ctx = slot.ctx;
    slot.ctx = nullptr; // the slot is empty from here; the caller frees ctx
    slot.in_use = false;
    slot.pending_release = false;
    slot.model_path.clear();
    slot.secondary_path.clear();
    slot.auto_release_ms = 0;
    return ctx;
}

void ModelCache::freeContext(ModelType t, void* ctx) {
    int idx = static_cast<int>(t);
    std::lock_guard<std::recursive_mutex> type_lock(mutexes_[idx]);
    try {
        switch (t) {
            case ModelType::WHISPER:
                whisper_free(static_cast<struct whisper_context*>(ctx));
                break;
            case ModelType::SENSE_VOICE:
                sense_voice_free(static_cast<struct sense_voice_context*>(ctx));
                break;
            case ModelType::QWEN3_ASR:
                delete static_cast<qwen3_asr::Qwen3ASR*>(ctx);
                break;
            case ModelType::QWEN3_ALIGNER:
                delete static_cast<qwen3_asr::ForcedAligner*>(ctx);
                break;
            case ModelType::PARAKEET:
                parakeet_free(static_cast<struct parakeet_context*>(ctx));
                break;
            case ModelType::CRISPASR_SESSION:
                crispasr_session_close(static_cast<crispasr_session*>(ctx));
                break;
            case ModelType::QWEN3_TTS:
                crispasr_session_close(static_cast<crispasr_session*>(ctx));
                break;
            default:
                break;
        }
        fprintf(stderr, "[ModelCache] Successfully freed %s context\n", modelTypeToString(t));
    } catch (...) {
        fprintf(stderr, "[ModelCache] Warning: Exception caught while freeing %s context\n", modelTypeToString(t));
    }
}

void ModelCache::countPendingFree(ModelType t) {
    // Counted while the slot is taken under global_mutex_, so a worker that
    // finds the slot empty also finds the free pending in mutex() and waits.
    std::lock_guard<std::mutex> pending_lock(pending_mutex_);
    pending_frees_[static_cast<int>(t)]++;
}

void ModelCache::finishPendingFree(ModelType t) {
    {
        std::lock_guard<std::mutex> pending_lock(pending_mutex_);
        pending_frees_[static_cast<int>(t)]--;
    }
    pending_cv_.notify_all();
}

void ModelCache::freeDetached(ModelType t, void* ctx) {
    try {
        std::thread([this, t, ctx]() {
            freeContext(t, ctx);
            finishPendingFree(t);
        }).detach();
    } catch (...) {
        // no thread to free it on: free it here rather than leave the count pending
        freeContext(t, ctx);
        finishPendingFree(t);
    }
}

void ModelCache::release(ModelType t, bool async) {
    void* ctx = nullptr;
    {
        std::lock_guard<std::mutex> lock(global_mutex_);
        ctx = takeSlotNoLock(t);
        if (ctx && async) {
            countPendingFree(t);
        }
    }
    if (!ctx) {
        return;
    }
    if (async) {
        freeDetached(t, ctx);
    } else {
        freeContext(t, ctx);
    }
}

bool ModelCache::releaseAll(std::chrono::milliseconds max_wait) {
    constexpr int n = static_cast<int>(ModelType::MODEL_TYPE_COUNT);
    void* ctxs[n] = {};
    {
        std::lock_guard<std::mutex> lock(global_mutex_);
        for (int i = 0; i < n; i++) {
            ctxs[i] = takeSlotNoLock(static_cast<ModelType>(i));
            if (ctxs[i]) {
                countPendingFree(static_cast<ModelType>(i));
            }
        }
    }
    for (int i = 0; i < n; i++) {
        if (ctxs[i]) {
            freeDetached(static_cast<ModelType>(i), ctxs[i]);
        }
    }

    // Wait for the frees, up to max_wait: the caller is the JS thread, often on
    // its way to quitting, and one free can be stuck behind Metal residency work
    // for minutes. A free still running when the process exits is left to the OS.
    std::unique_lock<std::mutex> pending_lock(pending_mutex_);
    const bool done = pending_cv_.wait_for(pending_lock, max_wait, [this] {
        for (int i = 0; i < n; i++) {
            if (pending_frees_[i] != 0) {
                return false;
            }
        }
        return true;
    });
    if (!done) {
        fprintf(stderr, "[ModelCache] releaseAll: frees still running after %lld ms; not waiting longer\n",
                (long long)max_wait.count());
    }
    return done;
}

void ModelCache::checkAutoRelease() {
    constexpr int n = static_cast<int>(ModelType::MODEL_TYPE_COUNT);
    void* ctxs[n] = {};
    {
        std::lock_guard<std::mutex> lock(global_mutex_);
        auto now = std::chrono::steady_clock::now();

        for (int i = 0; i < n; i++) {
            CacheSlot& slot = slots_[i];
            if (slot.ctx && !slot.in_use && slot.auto_release_ms > 0) {
                auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - slot.last_used).count();
                if (elapsed >= slot.auto_release_ms) {
                    fprintf(stderr, "[ModelCache] Auto-releasing idle model %s after %lld ms\n",
                            modelTypeToString(static_cast<ModelType>(i)), (long long)elapsed);
                    ctxs[i] = takeSlotNoLock(static_cast<ModelType>(i));
                    if (ctxs[i]) {
                        countPendingFree(static_cast<ModelType>(i));
                    }
                }
            }
        }
    }
    // called from the JS thread: free on detached threads
    for (int i = 0; i < n; i++) {
        if (ctxs[i]) {
            freeDetached(static_cast<ModelType>(i), ctxs[i]);
        }
    }
}

std::string ModelCache::getInfo() const {
    std::lock_guard<std::mutex> lock(global_mutex_);
    std::stringstream ss;
    ss << "{";
    bool first = true;
    for (int i = 0; i < static_cast<int>(ModelType::MODEL_TYPE_COUNT); i++) {
        const CacheSlot& slot = slots_[i];
        if (slot.ctx) {
            if (!first) ss << ", ";
            first = false;
            ss << "\"" << modelTypeToString(static_cast<ModelType>(i)) << "\": {"
               << "\"path\": \"" << slot.model_path << "\", "
               << "\"use_gpu\": " << (slot.use_gpu ? "true" : "false") << ", "
               << "\"in_use\": " << (slot.in_use ? "true" : "false") << "}";
        }
    }
    ss << "}";
    return ss.str();
}
