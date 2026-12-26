// ── context_attention_test — 逐层上下文策略宿主侧工具层（context_attention.hpp）──
// 覆盖：
//   1. context_anchor_flags：stride=0 全 0；stride=3 时 j%3==0 为 1；stride=1 全 1；
//      seq=0 空向量（无除零）
//   2. context_query_rows 布局：长度 BH*seq，[r] = r % seq（每行查询位置）
//   3. context_anchor_batch / context_anchor_rows 布局（BatchCol 按 (b,h) 块重复 /
//      RowBroadcast 每键行；stride=0 时两布局全 0）
//   4. ContextDecodePlan：不受限时 capacity==seq 且 slot 恒等；受限
//      （window=4, seq=8, prefix=2, stride=3）时 capacity==policy.capacity(seq)、
//      slot 在任一 q 的 visible_rows 集合上单射、visible_rows 与 naive 循环
//      policy.visible(q,k) 一致、capacity 不超 window+pinned 上界；另覆盖
//      capacity<seq 的受限形态（seq=16 → capacity=11，真省显存）
//   5. parse_gpt_layout / format_gpt_layout 往返："own:0@4"、"own:2@8:4:32"、
//      "rla,own:0@4,share"、"own:4,share" + 语义抽查（window/prefix/stride/custom、
//      RLA/share 条目）
// 退出码：0 = 通过，1 = 失败。
// ───────────────────────────────────────────────────────────────────────────

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>


int g_fail = 0;

#include "test_common.hpp"
import nn.layer;

namespace
{

void test_anchor_flags()
{
    std::printf("context_anchor_flags:\n");
    // stride=0 → 全 0（无锚点）
    {
        nn::ContextPolicy p;   // window=0, prefix=0, stride=0, custom=false
        const auto a = nn::context_anchor_flags(p, 7);
        CHECK(a.size() == 7, "长度 seq");
        bool all_zero = true;
        for (float v : a)
            all_zero = all_zero && v == 0.0f;
        CHECK(all_zero, "stride=0 全 0");
    }
    // stride=3 → j%3==0 为 1
    {
        nn::ContextPolicy p;
        p.stride = 3;
        const auto a = nn::context_anchor_flags(p, 10);
        CHECK(a.size() == 10, "长度 seq（stride=3）");
        bool ok = true;
        for (std::size_t j = 0; j < 10; ++j)
            ok = ok && a[j] == (j % 3 == 0 ? 1.0f : 0.0f);
        CHECK(ok, "stride=3: j%3==0 为 1");
    }
    // stride=1 → 全 1（每键皆锚点）
    {
        nn::ContextPolicy p;
        p.stride = 1;
        const auto a = nn::context_anchor_flags(p, 5);
        bool ok = true;
        for (float v : a)
            ok = ok && v == 1.0f;
        CHECK(ok, "stride=1 全 1");
    }
    // seq=0 → 空向量（边界：无除零）
    {
        nn::ContextPolicy p;
        p.stride = 3;
        CHECK(nn::context_anchor_flags(p, 0).empty(), "seq=0 空向量");
    }
}

void test_query_rows()
{
    std::printf("context_query_rows:\n");
    const std::size_t BH = 3;
    const std::size_t seq = 5;
    const auto q = nn::context_query_rows(BH, seq);
    CHECK(q.size() == BH * seq, "长度 BH*seq");
    bool ok = true;
    for (std::size_t r = 0; r < BH * seq; ++r)
        ok = ok && q[r] == static_cast<float>(r % seq);
    CHECK(ok, "[r] = r % seq（每行查询位置）");
    // 块边界抽查：第 2 块起点 r=seq 回绕到 0，块尾 r=BH*seq-1 → seq-1
    CHECK(q[5] == 0.0f && q[9] == 4.0f && q[14] == 4.0f, "块边界回绕（r=5→0, r=9→4, r=14→4）");
    // seq=0 → 空向量（无除零）
    CHECK(nn::context_query_rows(3, 0).empty(), "seq=0 空向量");
}
void test_anchor_layouts()
{
    std::printf("context_anchor_batch / context_anchor_rows:\n");
    nn::ContextPolicy p;
    p.stride = 2;   // anchor = [1,0,1,0,...]
    const std::size_t BH = 2;
    const std::size_t seq = 4;
    const auto ref = nn::context_anchor_flags(p, seq);
    CHECK(ref.size() == 4 && ref[0] == 1.0f && ref[1] == 0.0f && ref[2] == 1.0f && ref[3] == 0.0f,
          "参考 anchor = [1,0,1,0]");

    // BatchCol 布局：[bh*seq + c] = anchor[c]（按 (b,h) 块重复）
    const auto bc = nn::context_anchor_batch(BH, seq, p);
    CHECK(bc.size() == BH * seq, "batch 长度 BH*seq");
    bool ok_bc = true;
    for (std::size_t bh = 0; bh < BH; ++bh)
        for (std::size_t c = 0; c < seq; ++c)
            ok_bc = ok_bc && bc[bh * seq + c] == ref[c];
    CHECK(ok_bc, "batch: [bh*seq+c] = anchor[c]（按 (b,h) 块重复）");

    // RowBroadcast 布局：[r] = anchor[r % seq]（每键行）
    const auto rb = nn::context_anchor_rows(BH, seq, p);
    CHECK(rb.size() == BH * seq, "rows 长度 BH*seq");
    bool ok_rb = true;
    for (std::size_t r = 0; r < BH * seq; ++r)
        ok_rb = ok_rb && rb[r] == ref[r % seq];
    CHECK(ok_rb, "rows: [r] = anchor[r % seq]（每键行）");

    // stride=0 → 两布局全 0（锚点语义传播）
    nn::ContextPolicy p0;
    const auto bc0 = nn::context_anchor_batch(BH, seq, p0);
    const auto rb0 = nn::context_anchor_rows(BH, seq, p0);
    bool all0 = true;
    for (float v : bc0)
        all0 = all0 && v == 0.0f;
    for (float v : rb0)
        all0 = all0 && v == 0.0f;
    CHECK(all0, "stride=0 → 两布局全 0");
}

void test_decode_plan_unrestricted()
{
    std::printf("ContextDecodePlan（不受限）:\n");
    const std::size_t seq = 8;
    // window=0 → 不受限：capacity==seq 且 slot 恒等
    {
        nn::ContextPolicy p;
        const auto plan = nn::make_context_decode_plan(p, seq);
        CHECK(plan.capacity == seq, "不受限: capacity==seq");
        CHECK(plan.slot.size() == seq, "slot 长度 seq");
        bool identity = true;
        for (std::size_t k = 0; k < seq; ++k)
            identity = identity && plan.slot[k] == k;
        CHECK(identity, "不受限: slot 恒等");
        CHECK(!plan.restricted(seq), "restricted(seq)=false（window=0）");
    }
    // window >= seq → 同样不受限
    {
        nn::ContextPolicy p;
        p.window = 16;
        const auto plan = nn::make_context_decode_plan(p, seq);
        CHECK(plan.capacity == seq, "window>=seq: capacity==seq");
        bool identity = true;
        for (std::size_t k = 0; k < seq; ++k)
            identity = identity && plan.slot[k] == k;
        CHECK(identity, "window>=seq: slot 恒等");
    }
}
void test_decode_plan_restricted()
{
    std::printf("ContextDecodePlan（受限）:\n");
    // window=4, seq=8, prefix=2, stride=3（custom）
    nn::ContextPolicy p{4, 2, 3, true};
    const std::size_t seq = 8;
    CHECK(p.restricted(seq), "policy.restricted(8)=true");
    const auto plan = nn::make_context_decode_plan(p, seq);
    CHECK(plan.capacity == p.capacity(seq), "capacity==policy.capacity(seq)");
    CHECK(plan.capacity <= p.window + p.pinned(seq), "capacity 不超 window+pinned 上界");
    CHECK(plan.slot.size() == seq, "slot 长度 seq");
    bool in_range = true;
    for (std::size_t k = 0; k < seq; ++k)
        in_range = in_range && plan.slot[k] < plan.capacity;
    CHECK(in_range, "slot 值均落在 [0, capacity)");
    CHECK(plan.restricted(seq), "restricted(seq)=true（转发 policy）");
    // 任一 q：visible_rows 与 naive 循环一致 + slot 在该集合上单射
    for (std::size_t q = 0; q < seq; ++q)
    {
        const auto rows = plan.visible_rows(q);
        std::vector<std::size_t> naive;
        for (std::size_t k = 0; k <= q; ++k)
            if (p.visible(q, k))
                naive.push_back(plan.slot[k]);
        bool same = rows.size() == naive.size();
        for (std::size_t i = 0; same && i < naive.size(); ++i)
            same = rows[i] == naive[i];
        CHECK(same, ("visible_rows(" + std::to_string(q) + ") 与 naive 循环一致").c_str());
        bool injective = true;
        for (std::size_t i = 0; i < rows.size() && injective; ++i)
            for (std::size_t j = i + 1; j < rows.size(); ++j)
                injective = injective && rows[i] != rows[j];
        CHECK(injective, ("visible_rows(" + std::to_string(q) + ") 单射").c_str());
    }

    // capacity < seq 的受限形态：seq=16, prefix=2, stride=3, window=4
    // → pinned(16)=7, capacity=min(16, 7+4)=11（解码算力/显存随 capacity 缩放）
    nn::ContextPolicy p2{4, 2, 3, true};
    const std::size_t seq2 = 16;
    const auto plan2 = nn::make_context_decode_plan(p2, seq2);
    CHECK(plan2.capacity == p2.capacity(seq2), "seq=16: capacity==policy.capacity(seq)");
    CHECK(plan2.capacity < seq2, "seq=16: capacity<seq（真省显存）");
    CHECK(plan2.capacity == p2.pinned(seq2) + p2.window, "seq=16: capacity==pinned+window");
    bool in_range2 = true;
    for (std::size_t k = 0; k < seq2; ++k)
        in_range2 = in_range2 && plan2.slot[k] < plan2.capacity;
    CHECK(in_range2, "seq=16: slot 值均落在 [0, capacity)");
    // q=15（末查询位）：naive 一致 + 单射 + 可见行数 == 前缀+锚点+窗口 的期望
    const auto rows15 = plan2.visible_rows(15);
    std::vector<std::size_t> naive15;
    for (std::size_t k = 0; k <= 15; ++k)
        if (p2.visible(15, k))
            naive15.push_back(plan2.slot[k]);
    bool same15 = rows15.size() == naive15.size();
    for (std::size_t i = 0; same15 && i < naive15.size(); ++i)
        same15 = rows15[i] == naive15[i];
    CHECK(same15, "seq=16: q=15 visible_rows 与 naive 循环一致");
    bool inj15 = true;
    for (std::size_t i = 0; i < rows15.size() && inj15; ++i)
        for (std::size_t j = i + 1; j < rows15.size(); ++j)
            inj15 = inj15 && rows15[i] != rows15[j];
    CHECK(inj15, "seq=16: q=15 visible_rows 单射");
    CHECK(rows15.size() < seq2, "seq=16: q=15 可见行数 < seq（gather 省算力）");
}
void test_layout_roundtrip()
{
    std::printf("parse/format_gpt_layout 往返:\n");
    const char* cases[] = {"own:0@4", "own:2@8:4:32", "rla,own:0@4,share", "own:4,share"};
    for (const char* text : cases)
    {
        auto parsed = nn::parse_gpt_layout(text);
        CHECK(parsed.has_value(), ("parse ok: " + std::string(text)).c_str());
        if (!parsed)
            continue;
        const std::string out = nn::format_gpt_layout(*parsed);
        CHECK(out == text, ("round-trip: " + std::string(text)).c_str());
        if (out != text)
            std::printf("    got: %s\n", out.c_str());
    }
    // 语义抽查 1：own:2@8:4:32 → own 层 + window/prefix/stride/custom
    {
        auto parsed = nn::parse_gpt_layout("own:2@8:4:32");
        CHECK(parsed.has_value(), "parse own:2@8:4:32");
        if (parsed)
        {
            CHECK(parsed->size() == 1, "1 层");
            const auto& e = (*parsed)[0];
            CHECK(!e.share_kv, "own 层（share_kv=false）");
            CHECK(e.n_head_kv == 2, "n_head_kv=2");
            CHECK(e.attention == nn::AttentionKind::Full, "attention=Full");
            CHECK(e.context.window == 8, "window=8");
            CHECK(e.context.prefix == 4, "prefix=4");
            CHECK(e.context.stride == 32, "stride=32");
            CHECK(e.context.custom, "custom=true");
        }
    }
    // 语义抽查 2：rla,own:0@4,share → RLA / own@4 / share 三条目
    {
        auto parsed = nn::parse_gpt_layout("rla,own:0@4,share");
        CHECK(parsed.has_value(), "parse rla,own:0@4,share");
        if (parsed)
        {
            CHECK(parsed->size() == 3, "3 层");
            CHECK((*parsed)[0].attention == nn::AttentionKind::RLA, "layer0 = RLA");
            CHECK(!(*parsed)[1].share_kv && (*parsed)[1].context.window == 4,
                  "layer1 = own@4");
            CHECK((*parsed)[2].share_kv, "layer2 = share");
        }
    }
}

}  // namespace

int main()
{
    std::puts("=== context_attention (context_attention.hpp) ===");
    test_anchor_flags();
    test_query_rows();
    test_anchor_layouts();
    test_decode_plan_unrestricted();
    test_decode_plan_restricted();
    test_layout_roundtrip();
    std::printf("\ncontext_attention_test: %d failure(s)\n", g_fail);
    return g_fail != 0 ? 1 : 0;
}
