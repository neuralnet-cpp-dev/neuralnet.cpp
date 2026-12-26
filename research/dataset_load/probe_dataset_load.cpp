// ── probe_dataset_load.cpp — .nndataset 加载/取数路径实测探针 ──────────────
//
// 用途（对应 research/dataset_load/REPORT.md 的四段式口径）：
//   open     Dataset::open 耗时（label + 根 kvrec + doc_index 解析）
//   load     Dataset::load_text 全量物化耗时与常驻（当前训练启动路径）
//   stream   随机窗口取数：ifstream seek + read（每 window 一次 seek）
//   mmap     随机窗口取数：只读内存映射直读（规划中的流式后端）
//   sha      数据集身份 sha256（启动路径的第二次全量 pass）
//   index    doc_index → 每 doc token 数的反演（零 IO 派生前缀和）
//   scan     对照：逐 doc seek 读块头建索引（说明反演不可替代）
//
// 本探针只调公开/稳定入口（kvrec::KeyValueRecord + nn::Dataset），不触碰
// nn::detail 内部实现；映射部分自带平台分支（该能力落地后归 kvrec）。
//
// 构建（Windows / clang++ GNU 驱动；Linux 同命令去掉 -D_CRT_SECURE_NO_WARNINGS）：
//   clang++ -std=c++2b -O2 -fno-exceptions -D_CRT_SECURE_NO_WARNINGS \
//       -Iinclude -Iexstl/include -Ikvrec/include \
//       research/dataset_load/probe_dataset_load.cpp -o build/probe_dataset_load
// 运行：
//   build/probe_dataset_load <path.nndataset> open|load|stream|mmap|sha|index|scan [seq] [bs] [batches]
// ─────────────────────────────────────────────────────────────────────────

#include <neuralnet.cpp/core_file.hpp>   // nn::sha256_file_hex（数据集身份）
#include <neuralnet.cpp/dataset.hpp>     // nn::Dataset（对照：当前启动路径）

#include <kvrec/kvrecord.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <string_view>
#include <vector>

#if defined(_WIN32)
#define NOMINMAX
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace
{
using clk = std::chrono::steady_clock;

double sec_since(clk::time_point t0)
{
    return std::chrono::duration<double>(clk::now() - t0).count();
}

// ── 只读整文件映射（RAII）──────────────────────────────────────────────────
class ReadOnlyMap
{
public:
    static bool open(const char* path, ReadOnlyMap& out)
    {
#if defined(_WIN32)
        HANDLE f = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                               FILE_ATTRIBUTE_NORMAL, nullptr);
        if (f == INVALID_HANDLE_VALUE) return false;
        LARGE_INTEGER sz;
        if (!GetFileSizeEx(f, &sz) || sz.QuadPart == 0) { CloseHandle(f); return false; }
        HANDLE m = CreateFileMappingA(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (m == nullptr) { CloseHandle(f); return false; }
        const void* base = MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
        if (base == nullptr) { CloseHandle(m); CloseHandle(f); return false; }
        out.size_ = static_cast<std::uint64_t>(sz.QuadPart);
        out.base_ = static_cast<const char*>(base);
        out.map_ = m;
        out.file_ = f;
#else
        const int fd = ::open(path, O_RDONLY);
        if (fd < 0) return false;
        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size <= 0) { ::close(fd); return false; }
        void* base = ::mmap(nullptr, static_cast<std::size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
        if (base == MAP_FAILED) { ::close(fd); return false; }
        out.size_ = static_cast<std::uint64_t>(st.st_size);
        out.base_ = static_cast<const char*>(base);
        out.file_ = fd;
#endif
        return true;
    }

    ReadOnlyMap() = default;
    ReadOnlyMap(const ReadOnlyMap&) = delete;
    ReadOnlyMap& operator=(const ReadOnlyMap&) = delete;
    ~ReadOnlyMap()
    {
        if (base_ == nullptr) return;
#if defined(_WIN32)
        UnmapViewOfFile(base_);
        CloseHandle(static_cast<HANDLE>(map_));
        CloseHandle(static_cast<HANDLE>(file_));
#else
        ::munmap(const_cast<char*>(base_), static_cast<std::size_t>(size_));
        ::close(file_);
#endif
    }

    [[nodiscard]] std::string_view bytes() const noexcept { return {base_, static_cast<std::size_t>(size_)}; }

private:
    const char* base_ = nullptr;
    std::uint64_t size_ = 0;
#if defined(_WIN32)
    void* map_ = nullptr;
    void* file_ = nullptr;
#else
    int file_ = -1;
#endif
};

// ── 子集索引：doc 字节偏移 + token 前缀和（后者由块长定式零 IO 反演）──────
struct SubsetIndex
{
    std::vector<std::uint64_t> doc_bytes;    // doc_index（num_docs + 1）
    std::vector<std::uint64_t> tok_begin;    // 每 doc 起始 token（num_docs + 1）
    std::uint64_t tokens = 0;
    bool has_mask = false;                   // loss_scope=assistant
};

// 块长定式（与 .nndataset 写侧的 doc_block_size 同源）：
//   [token_count u64][count × u64 tokens][count × u8 mask（仅 assistant）]
bool invert_tok_begin(SubsetIndex& ix, double* ms)
{
    const std::uint64_t per_tok = ix.has_mask ? 9u : 8u;
    const std::size_t n = ix.doc_bytes.size() - 1;
    ix.tok_begin.assign(n + 1, 0);
    auto t0 = clk::now();
    for (std::size_t i = 0; i < n; ++i)
    {
        const std::uint64_t span = ix.doc_bytes[i + 1] - ix.doc_bytes[i];
        if (span < 8 || (span - 8) % per_tok != 0) return false;
        ix.tok_begin[i + 1] = ix.tok_begin[i] + (span - 8) / per_tok;
    }
    ix.tokens = ix.tok_begin[n];
    if (ms != nullptr) *ms = sec_since(t0) * 1e3;
    return true;
}

kvrec::KeyValueRecord parse_root_stream(std::ifstream& ifs, std::uint64_t fsize, bool& ok)
{
    kvrec::KvReadAt read = [&ifs, fsize](std::uint64_t addr, std::uint64_t len)
        -> exstl::Result<std::string>
    {
        if (addr > fsize || len > fsize - addr) return std::unexpected(exstl::Error{"越界读取"});
        std::string buf(static_cast<std::size_t>(len), '\0');
        ifs.clear();
        ifs.seekg(static_cast<std::streamoff>(addr), std::ios::beg);
        ifs.read(buf.data(), static_cast<std::streamsize>(len));
        if (!ifs) return std::unexpected(exstl::Error{"读取失败"});
        return buf;
    };
    auto r = kvrec::KeyValueRecord::parse_at(read, nn::FILE_LABEL_SIZE);
    ok = r.has_value();
    return ok ? std::move(*r) : kvrec::KeyValueRecord{};
}

bool load_index_stream(const char* path, SubsetIndex& ix, double& t_parse_ms, double& t_invert_ms)
{
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    ifs.seekg(0, std::ios::end);
    const auto fsize = static_cast<std::uint64_t>(ifs.tellg());
    auto t0 = clk::now();
    bool ok = false;
    kvrec::KeyValueRecord root = parse_root_stream(ifs, fsize, ok);
    if (!ok) return false;
    kvrec::KeyValueRecord companion, gen, train;
    if (root.get("companion", companion) && companion.get("gen", gen))
    {
        std::string scope;
        if (gen.get("loss_scope", scope)) ix.has_mask = (scope == "assistant");
    }
    if (!root.get("train", train)) return false;
    if (!train.get("doc_index", ix.doc_bytes)) return false;
    t_parse_ms = sec_since(t0) * 1e3;
    return invert_tok_begin(ix, &t_invert_ms);
}

bool load_index_mapped(const ReadOnlyMap& m, SubsetIndex& ix, double& t_parse_ms, double& t_invert_ms)
{
    auto t0 = clk::now();
    auto rec = kvrec::KeyValueRecord::parse_at(kvrec::kvrec_memory_source(m.bytes()),
                                               nn::FILE_LABEL_SIZE);
    if (!rec) return false;
    kvrec::KeyValueRecord companion, gen, train;
    if (rec->get("companion", companion) && companion.get("gen", gen))
    {
        std::string scope;
        if (gen.get("loss_scope", scope)) ix.has_mask = (scope == "assistant");
    }
    if (!rec->get("train", train)) return false;
    if (!train.get("doc_index", ix.doc_bytes)) return false;
    t_parse_ms = sec_since(t0) * 1e3;
    return invert_tok_begin(ix, &t_invert_ms);
}

std::size_t doc_of(const SubsetIndex& ix, std::uint64_t tok_off)
{
    return static_cast<std::size_t>(
               std::upper_bound(ix.tok_begin.begin(), ix.tok_begin.end(), tok_off) -
               ix.tok_begin.begin()) - 1;
}

// ── 随机窗口取数：ifstream（每段一次 seek + read）─────────────────────────
double bench_windows_stream(const char* path, const SubsetIndex& ix, std::size_t seq,
                            std::size_t bs, std::size_t batches, std::uint64_t& got,
                            std::size_t span_samples)
{
    std::ifstream ifs(path, std::ios::binary);
    std::vector<std::uint64_t> buf(seq + 1);
    const std::size_t nd = ix.doc_bytes.size() - 1;
    std::mt19937_64 rng(12345);
    std::uniform_int_distribution<std::size_t> pick(0, span_samples - 1);
    got = 0;
    auto t0 = clk::now();
    for (std::size_t b = 0; b < batches; ++b)
    {
        for (std::size_t k = 0; k < bs; ++k)
        {
            std::uint64_t off = static_cast<std::uint64_t>(pick(rng)) * seq;
            std::size_t left = seq;
            std::size_t d = doc_of(ix, off);
            while (left > 0 && d < nd)
            {
                const std::uint64_t in_doc = off - ix.tok_begin[d];
                const std::uint64_t avail = ix.tok_begin[d + 1] - ix.tok_begin[d] - in_doc;
                const std::size_t n = static_cast<std::size_t>(std::min<std::uint64_t>(left, avail));
                ifs.clear();
                ifs.seekg(static_cast<std::streamoff>(ix.doc_bytes[d] + 8 + in_doc * 8), std::ios::beg);
                ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(n * 8));
                got += n;
                left -= n;
                off += n;
                ++d;
            }
        }
    }
    return sec_since(t0);
}

// ── 随机窗口取数：映射直读（零 seek、零中间缓冲）──────────────────────────
double bench_windows_mapped(const ReadOnlyMap& m, const SubsetIndex& ix, std::size_t seq,
                            std::size_t bs, std::size_t batches, std::uint64_t& got,
                            std::size_t span_samples)
{
    const char* base = m.bytes().data();
    std::vector<std::uint64_t> buf(seq + 1);
    const std::size_t nd = ix.doc_bytes.size() - 1;
    std::mt19937_64 rng(12345);
    std::uniform_int_distribution<std::size_t> pick(0, span_samples - 1);
    got = 0;
    auto t0 = clk::now();
    for (std::size_t b = 0; b < batches; ++b)
    {
        for (std::size_t k = 0; k < bs; ++k)
        {
            std::uint64_t off = static_cast<std::uint64_t>(pick(rng)) * seq;
            std::size_t left = seq;
            std::size_t d = doc_of(ix, off);
            std::size_t at = 0;
            while (left > 0 && d < nd)
            {
                const std::uint64_t in_doc = off - ix.tok_begin[d];
                const std::uint64_t avail = ix.tok_begin[d + 1] - ix.tok_begin[d] - in_doc;
                const std::size_t n = static_cast<std::size_t>(std::min<std::uint64_t>(left, avail));
                std::memcpy(buf.data() + at, base + ix.doc_bytes[d] + 8 + in_doc * 8, n * 8);
                at += n;
                got += n;
                left -= n;
                off += n;
                ++d;
            }
        }
    }
    return sec_since(t0);
}

// ── 对照：逐 doc seek 读块头建索引（不可替代反演的证据）──────────────────
double bench_header_scan(const char* path, const SubsetIndex& ix, std::uint64_t& tokens)
{
    std::ifstream ifs(path, std::ios::binary);
    const std::size_t nd = ix.doc_bytes.size() - 1;
    tokens = 0;
    auto t0 = clk::now();
    for (std::size_t i = 0; i < nd; ++i)
    {
        ifs.clear();
        ifs.seekg(static_cast<std::streamoff>(ix.doc_bytes[i]), std::ios::beg);
        std::uint64_t c = 0;
        ifs.read(reinterpret_cast<char*>(&c), 8);
        tokens += c;
    }
    return sec_since(t0);
}
}  // namespace

int main(int argc, char** argv)
{
    if (argc < 3)
    {
        std::printf("usage: probe_dataset_load <path.nndataset> open|load|stream|mmap|sha|index|scan"
                    " [seq] [bs] [batches]\n");
        return 2;
    }
    const char* path = argv[1];
    const std::string mode = argv[2];
    const std::size_t seq = (argc > 3) ? std::strtoull(argv[3], nullptr, 10) : 256;
    const std::size_t bs = (argc > 4) ? std::strtoull(argv[4], nullptr, 10) : 32;
    const std::size_t batches = (argc > 5) ? std::strtoull(argv[5], nullptr, 10) : 2000;

    if (mode == "open" || mode == "load")
    {
        auto t0 = clk::now();
        auto ds_r = nn::Dataset::open(path);
        const double t_open = sec_since(t0);
        if (!ds_r)
        {
            std::printf("open 失败: %s\n", ds_r.error().message.c_str());
            return 1;
        }
        std::printf("[open] %.3f s  train_docs=%llu test_docs=%llu loss_scope=%s\n", t_open,
                    static_cast<unsigned long long>(ds_r->info().num_docs),
                    static_cast<unsigned long long>(ds_r->info().test_docs),
                    ds_r->info().loss_scope.c_str());
        if (mode == "open") return 0;

        auto t1 = clk::now();
        auto corpus = ds_r->load_text(nn::DatasetSubset::Train);
        const double t_load = sec_since(t1);
        if (!corpus)
        {
            std::printf("load_text 失败: %s\n", corpus.error().message.c_str());
            return 1;
        }
        const std::size_t tok = corpus->token_flow.size();
        const double mb = static_cast<double>(corpus->token_flow.capacity() * sizeof(std::size_t) +
                                             corpus->doc_ids.capacity() * sizeof(std::size_t) +
                                             corpus->loss_mask.capacity()) /
                          (1024.0 * 1024.0);
        std::printf("[load_text] %.2f s  tokens=%zu (%.1f Mtok/s)  常驻 %.0f MB (%.2f B/token)\n",
                    t_load, tok, static_cast<double>(tok) / t_load / 1e6, mb,
                    tok ? mb * 1024.0 * 1024.0 / static_cast<double>(tok) : 0.0);
        return 0;
    }

    if (mode == "sha")
    {
        auto t0 = clk::now();
        auto hex = nn::sha256_file_hex(path);
        const double s = sec_since(t0);
        if (!hex)
        {
            std::printf("sha 失败: %s\n", hex.error().message.c_str());
            return 1;
        }
        std::printf("[sha256] %.2f s  %s\n", s, hex->c_str());
        return 0;
    }

    SubsetIndex ix;
    double t_parse = 0, t_invert = 0;
    if (mode == "stream" || mode == "index" || mode == "scan")
    {
        if (!load_index_stream(path, ix, t_parse, t_invert))
        {
            std::printf("索引解析失败\n");
            return 1;
        }
    }
    else if (mode == "mmap")
    {
        ReadOnlyMap m;
        if (!ReadOnlyMap::open(path, m))
        {
            std::printf("映射失败\n");
            return 1;
        }
        if (!load_index_mapped(m, ix, t_parse, t_invert))
        {
            std::printf("索引解析失败\n");
            return 1;
        }
        std::printf("[mmap] 映射 %llu MB；根记录 %.2f ms；反演 %.2f ms\n",
                    static_cast<unsigned long long>(m.bytes().size() >> 20), t_parse, t_invert);
        const std::size_t span = std::min<std::size_t>(50000, ix.tokens / seq);
        std::uint64_t got = 0;
        const double s = bench_windows_mapped(m, ix, seq, bs, batches, got, span);
        std::printf("[mmap 取数] %zu batch（%.1f Mtok）%.3f ms/batch，%.2f us/window，%.0f MB/s\n",
                    batches, static_cast<double>(got) / 1e6, s * 1e3 / static_cast<double>(batches),
                    s * 1e6 / static_cast<double>(batches * bs),
                    static_cast<double>(got) * 8.0 / s / 1e6);
        return 0;
    }

    std::printf("[open/index] docs=%zu tokens=%llu 根记录 %.2f ms，反演 %.2f ms\n",
                ix.doc_bytes.size() - 1, static_cast<unsigned long long>(ix.tokens), t_parse,
                t_invert);

    if (mode == "index") return 0;

    if (mode == "scan")
    {
        std::uint64_t tokens = 0;
        const double s = bench_header_scan(path, ix, tokens);
        std::printf("[块头扫描] %.2f s  tokens=%llu（%.1f us/doc）\n", s,
                    static_cast<unsigned long long>(tokens),
                    s * 1e6 / static_cast<double>(ix.doc_bytes.size() - 1));
        return 0;
    }

    // mode == "stream"
    const std::size_t span = std::min<std::size_t>(50000, ix.tokens / seq);
    std::uint64_t got = 0;
    const double s = bench_windows_stream(path, ix, seq, bs, batches, got, span);
    std::printf("[ifstream 取数] %zu batch（%.1f Mtok）%.3f ms/batch，%.2f us/window，%.0f MB/s\n",
                batches, static_cast<double>(got) / 1e6, s * 1e3 / static_cast<double>(batches),
                s * 1e6 / static_cast<double>(batches * bs), static_cast<double>(got) * 8.0 / s / 1e6);
    return 0;
}
