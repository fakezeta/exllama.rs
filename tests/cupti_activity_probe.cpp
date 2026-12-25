// Development-only CUPTI activity collector for matched direct-decode tests.
// This DLL is loaded only by opt-in tests and is not linked into the server.
#include <cupti.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <mutex>
#include <atomic>
#include <malloc.h>

namespace {
constexpr size_t BUFFER_SIZE = 8 * 1024 * 1024;
std::mutex output_mutex;
FILE* output_file = nullptr;
std::atomic<size_t> dropped{0};
std::atomic<int> callback_error{0};

void CUPTIAPI request_buffer(uint8_t** buffer, size_t* size, size_t* max_records) {
    *buffer = static_cast<uint8_t*>(_aligned_malloc(BUFFER_SIZE, 64));
    *size = *buffer ? BUFFER_SIZE : 0;
    *max_records = 0;
    if (!*buffer) callback_error.store(1);
}
void CUPTIAPI complete_buffer(CUcontext context, uint32_t stream, uint8_t* buffer,
                              size_t, size_t valid) {
    if (!buffer) return;
    size_t lost = 0;
    if (cuptiActivityGetNumDroppedRecords(context, stream, &lost) != CUPTI_SUCCESS)
        callback_error.store(1);
    dropped.fetch_add(lost);
    std::lock_guard<std::mutex> guard(output_mutex);
    CUpti_Activity* record = nullptr;
    CUptiResult next = CUPTI_SUCCESS;
    while (valid && (next = cuptiActivityGetNextRecord(buffer, valid, &record)) == CUPTI_SUCCESS) {
        switch (record->kind) {
        case CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL: {
            auto* k = reinterpret_cast<CUpti_ActivityKernel10*>(record);
            std::fprintf(output_file, "kernel\t%llu\t%llu\t%u\t%u\t%u\t%u\t%u\t%u\t%s\n",
                static_cast<unsigned long long>(k->start), static_cast<unsigned long long>(k->end),
                k->gridX, k->gridY, k->gridZ, k->blockX, k->blockY, k->blockZ,
                k->name ? k->name : "unknown");
            break;
        }
        case CUPTI_ACTIVITY_KIND_DRIVER:
        case CUPTI_ACTIVITY_KIND_RUNTIME: {
            auto* a = reinterpret_cast<CUpti_ActivityAPI*>(record);
            const char* name = nullptr;
            const auto domain = record->kind == CUPTI_ACTIVITY_KIND_DRIVER
                ? CUPTI_CB_DOMAIN_DRIVER_API : CUPTI_CB_DOMAIN_RUNTIME_API;
            if (cuptiGetCallbackName(domain, a->cbid, &name) != CUPTI_SUCCESS) name = "unknown";
            std::fprintf(output_file, "api\t%llu\t%llu\t%s\t%s\n",
                static_cast<unsigned long long>(a->start), static_cast<unsigned long long>(a->end),
                domain == CUPTI_CB_DOMAIN_DRIVER_API ? "driver" : "runtime", name ? name : "unknown");
            break;
        }
        case CUPTI_ACTIVITY_KIND_MEMORY2: {
            auto* m = reinterpret_cast<CUpti_ActivityMemory4*>(record);
            std::fprintf(output_file, "memory\t%llu\t%u\t%u\t%llu\t%u\n",
                static_cast<unsigned long long>(m->timestamp),
                static_cast<unsigned>(m->memoryOperationType), static_cast<unsigned>(m->memoryKind),
                static_cast<unsigned long long>(m->bytes), m->isAsync);
            break;
        }
        default: break;
        }
    }
    if (valid && next != CUPTI_ERROR_MAX_LIMIT_REACHED) callback_error.store(1);
    _aligned_free(buffer);
}
int check(CUptiResult result, const char* operation) {
    if (result == CUPTI_SUCCESS) return 0;
    const char* text = nullptr;
    cuptiGetResultString(result, &text);
    std::fprintf(stderr, "CUPTI %s failed: %s\n", operation, text ? text : "unknown");
    return 1;
}
}

extern "C" __declspec(dllexport) int cupti_probe_start(const char* path) {
    if (output_file) return 1;
    output_file = std::fopen(path, "wb");
    if (!output_file) return 2;
    if (check(cuptiActivityRegisterCallbacks(request_buffer, complete_buffer), "register") ||
        check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL), "kernel enable") ||
        check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_DRIVER), "driver enable") ||
        check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_RUNTIME), "runtime enable") ||
        check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMORY2), "memory enable")) return 3;
    return 0;
}
extern "C" __declspec(dllexport) int cupti_probe_stop() {
    int error = 0;
    error |= check(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL), "kernel disable");
    error |= check(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_DRIVER), "driver disable");
    error |= check(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_RUNTIME), "runtime disable");
    error |= check(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_MEMORY2), "memory disable");
    error |= check(cuptiActivityFlushAll(0), "flush");
    {
        std::lock_guard<std::mutex> guard(output_mutex);
        std::fprintf(output_file, "summary\tdropped\t%zu\tcallback_error\t%d\n", dropped.load(), callback_error.load());
        std::fclose(output_file);
        output_file = nullptr;
    }
    return error || dropped.load() || callback_error.load() ? 4 : 0;
}
