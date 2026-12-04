#include "apps/dev/diff_graphics.hpp"
#include "apps/dev/diff_rt.hpp"
#include "apps/dev/diff_shaders.hpp"
#include "apps/dev/time_shaders.hpp"
#include "apps/dev/replay_bink.hpp"
#include "apps/dev/shader_archive.hpp"
#include "apps/dev/validate_shaders.hpp"
#include "common/pe_image.hpp"
#include "shader/compiler.hpp"
#include "shader/dxbc.hpp"
#include "shader/gfx10_isa.hpp"
#include "shader/xbox_container.hpp"
#include "xbox/hle_registry.hpp"

#ifdef AME_HAS_RDNA2_ORACLE
#include "rdna2_oracle/validator.hpp"
#endif
#ifdef AME_HAS_BENCH_SHADERS
#include "apps/dev/bench_shaders.hpp"
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace
{
    void printUsage(const char* argv0)
    {
        std::fprintf(stderr,
                     "Usage: %s <command> [args...]\n"
                     "\n"
                     "Commands:\n"
                     "  inspect <pe_path>          Print PE32+ header, sections, imports, exports, and TLS summary\n"
                     "  census <pe_path>           Run Xbox HLE import census grouped by DLL\n"
                     "  shader-info <dxbc_path>    Inspect DXBC container and Xbox Series native GFX10.3 programs\n"
                     "  scan-shaders <paths...>    Full RDNA2 hardware/ISA feature census across RPF/DLL/EXE/DXBC files\n"
                     "  validate-shaders [paths]   Batch compile native programs to SPIR-V + spirv-val failure census\n"
                     "  diff-shaders <rpf>         Run compute programs wave-emulated and per thread, compare outputs\n"
                     "  diff-graphics <rpf>        Draw pixel shaders translated by the emitter and the IR, compare\n"
                     "  diff-rt <rpf> --name S     Run RT compute programs emulated and lifted on synthetic scenes\n"
                     "  time-shaders <rpf> --name S  GPU time of compute programs over host and device-local buffers\n"
                     "  replay-bink --ps <spv>     Draw the Bink YUV->RGB pass as the runtime does; check chroma rows\n"
#ifdef AME_HAS_BENCH_SHADERS
                     "  bench-shaders [paths]      SPIR-V optimizer size/time and driver compile cost per program\n"
#endif
#ifdef AME_HAS_RDNA2_ORACLE
                     "  oracle-smoke               Run built-in GFX10.3 compute shader on Radeon vs Vulkan\n"
#endif
                     ,
                     argv0);
    }

    std::string formatSectionFlags(uint32_t ch)
    {
        std::string flags;
        flags.reserve(4);
        flags.push_back((ch & 0x40000000u) ? 'R' : '-');
        flags.push_back((ch & 0x80000000u) ? 'W' : '-');
        flags.push_back((ch & 0x20000000u) ? 'X' : '-');
        return flags;
    }

    int cmdInspect(const std::filesystem::path& pe_path)
    {
        std::string err;
        auto img = ame::pe::Image::loadFile(pe_path, &err);
        if (!img)
        {
            std::fprintf(stderr, "error: %s\n", err.c_str());
            return 1;
        }

        size_t total_import_symbols = 0;
        for (const auto& mod : img->imports)
        {
            total_import_symbols += mod.symbols.size();
        }

        std::printf("PE32+ Image: %s\n", pe_path.string().c_str());
        std::printf("  Machine:           0x%04X\n", img->machine);
        std::printf("  Image Base:        0x%016" PRIX64 "\n", img->image_base);
        std::printf("  Entry Point RVA:   0x%08" PRIX32 "\n", img->entry_point_rva);
        std::printf("  Size of Image:     0x%08" PRIX32 " (%" PRIu32 " bytes)\n", img->size_of_image,
                    img->size_of_image);
        std::printf("  Subsystem:         %u\n", img->subsystem);
        std::printf("  Sections:          %zu\n", img->sections.size());
        std::printf("  Import DLLs:       %zu\n", img->imports.size());
        std::printf("  Imported Symbols:  %zu\n", total_import_symbols);
        std::printf("  Exports:           %zu\n", img->exports.size());
        std::printf("  Base Relocations:  %zu\n", img->relocations.size());
        std::printf("  TLS Directory:     %s\n", img->tls.has_value() ? "present" : "absent");
        if (img->tls.has_value())
        {
            std::printf("    Index VA:        0x%016" PRIX64 "\n", img->tls->index_va);
            std::printf("    Callbacks VA:    0x%016" PRIX64 "\n", img->tls->callbacks_va);
            std::printf("    Raw Data:        0x%016" PRIX64 " .. 0x%016" PRIX64 " (zero-fill %" PRIu32 ")\n",
                        img->tls->raw_data_start, img->tls->raw_data_end, img->tls->zero_fill_size);
        }

        if (!img->sections.empty())
        {
            std::printf("\nSections:\n");
            std::printf("  %-10s  %-10s  %-10s  %-10s  %-10s  %-5s  %s\n", "Name", "VirtAddr", "VirtSize", "RawOff",
                        "RawSize", "Perm", "Characteristics");
            for (const auto& sec : img->sections)
            {
                const std::string perm = formatSectionFlags(sec.characteristics);
                std::printf("  %-10s  0x%08" PRIX32 "  0x%08" PRIX32 "  0x%08" PRIX32 "  0x%08" PRIX32
                            "  %-5s  0x%08" PRIX32 "\n",
                            sec.name.c_str(), sec.virtual_address, sec.virtual_size, sec.raw_offset, sec.raw_size,
                            perm.c_str(), sec.characteristics);
            }
        }

        return 0;
    }

    int cmdCensus(const std::filesystem::path& pe_path)
    {
        std::string err;
        auto img = ame::pe::Image::loadFile(pe_path, &err);
        if (!img)
        {
            std::fprintf(stderr, "error: %s\n", err.c_str());
            return 1;
        }

        ame::xbox::HleRegistry registry{};
        const auto census = registry.analyzeImports(*img);

        std::printf("Import Census: %s\n", pe_path.string().c_str());
        std::printf("  Total Imports:        %zu\n", census.total_imports);
        std::printf("  HLE Handled:          %zu\n", census.hle_handled);
        std::printf("  Windows System DLLs:  %zu\n", census.system_dll_imports);
        std::printf("  Missing Xbox Imports: %zu\n", census.xbox_missing);

        if (!census.missing_by_dll.empty())
        {
            std::vector<std::pair<std::string, size_t>> sorted(census.missing_by_dll.begin(),
                                                               census.missing_by_dll.end());
            std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) {
                return a.second != b.second ? a.second > b.second : a.first < b.first;
            });

            std::printf("\nMissing Xbox Imports by DLL:\n");
            for (const auto& [dll, count] : sorted)
            {
                std::printf("  %-40s  %zu\n", dll.c_str(), count);
            }
        }

        return 0;
    }

    int cmdShaderInfo(const std::filesystem::path& dxbc_path)
    {
        std::ifstream f(dxbc_path, std::ios::binary | std::ios::ate);
        if (!f)
        {
            std::fprintf(stderr, "error: failed to open DXBC file: %s\n", dxbc_path.string().c_str());
            return 1;
        }
        const auto file_size = f.tellg();
        if (file_size <= 0)
        {
            std::fprintf(stderr, "error: empty DXBC file: %s\n", dxbc_path.string().c_str());
            return 1;
        }
        std::vector<uint8_t> bytes(static_cast<size_t>(file_size));
        f.seekg(0);
        if (!f.read(reinterpret_cast<char*>(bytes.data()), file_size))
        {
            std::fprintf(stderr, "error: failed to read DXBC file: %s\n", dxbc_path.string().c_str());
            return 1;
        }

        std::string err;
        auto container = ame::shader::DxbcContainer::parse(bytes, &err);
        if (!container)
        {
            std::fprintf(stderr, "error: DXBC parse failed: %s\n", err.c_str());
            return 1;
        }

        std::printf("DXBC Container: %s (v%u.%u, %zu bytes, %zu parts)\n", dxbc_path.string().c_str(),
                    container->version_major, container->version_minor, bytes.size(), container->parts.size());
        std::printf("Parts:\n");
        for (size_t i = 0; i < container->parts.size(); ++i)
        {
            const auto& part = container->parts[i];
            std::printf("  [%zu] %s  offset=0x%08" PRIX32 "  size=%zu\n", i, part.id.str().c_str(), part.offset,
                        part.data.size());
        }

        std::string extract_err;
        auto programs = ame::shader::extractXboxPrograms(*container, &extract_err);
        if (!programs)
        {
            std::printf("\nXbox Native Programs: none (%s)\n", extract_err.c_str());
            return 1;
        }

        std::printf("\nXbox Native Programs: %zu\n", programs->size());
        for (size_t i = 0; i < programs->size(); ++i)
        {
            const auto& prog = (*programs)[i];
            std::printf("\nProgram [%zu]:\n", i);
            std::printf("  Stage:             %s\n", ame::shader::hwStageName(prog.stage));
            std::printf("  Wave Mode:         %s\n", prog.wave32 ? "wave32" : "wave64");
            std::printf("  VGPRs / SGPRs:     %" PRIu32 " / %" PRIu32 "\n", prog.vgpr_count, prog.sgpr_count);
            std::printf("  LDS Bytes:         %" PRIu32 "\n", prog.lds_bytes);
            std::printf("  Threadgroup Size:  %" PRIu32 " x %" PRIu32 " x %" PRIu32 "\n", prog.threadgroup_size[0],
                        prog.threadgroup_size[1], prog.threadgroup_size[2]);
            std::printf("  Code Dwords:       %zu (%zu bytes)\n", prog.code.size(), prog.code.size() * 4);
            if (prog.stage == ame::shader::HwStage::cs)
            {
                std::printf("  User SGPRs:        %" PRIu32 " (COMPUTE_PGM_RSRC2 0x%08" PRIX32 ")\n",
                            (prog.compute_pgm_rsrc2 >> 1) & 0x1Fu, prog.compute_pgm_rsrc2);
            }
            std::printf("  Root Layout Count: %zu\n", prog.root_layout.size());
            for (const auto& rl : prog.root_layout)
            {
                std::printf("    type %" PRIu32 " slot %u user data %u (%" PRIu32 " sgprs) table +%" PRIu32 " dw, reg %" PRIu32 "\n",
                            rl.root_type, rl.root_slot, rl.first_user_data_dword, rl.user_sgprs, rl.table_offset_dwords,
                            rl.base_register);
            }
            std::printf("  Used Resources:    %zu\n", prog.used_resources.size());
            for (const auto& ur : prog.used_resources)
            {
                std::printf("    resource type %u root type %u slot %u user data %u table +%" PRIu32
                            " dw, lower bound %" PRIu32 ", stride %" PRIu32 ", %u dwords\n",
                            ur.resource_type, ur.root_type, ur.root_slot, ur.first_user_data_dword, ur.table_offset_dwords,
                            ur.lower_bound, ur.stride, ur.descriptor_dwords);
            }

            std::string compile_err;
            auto compiled = ame::shader::compileXboxProgram(prog, &compile_err);
            if (compiled)
            {
                std::printf("  SPIR-V Compile:    OK (%zu words)\n", compiled->words.size());
                if (!compiled->disassembly.empty())
                {
                    std::printf("  Disassembly:\n%s\n", compiled->disassembly.c_str());
                }
            }
            else
            {
                std::printf("  SPIR-V Compile:    FAILED (%s)\n", compile_err.c_str());
                if (auto decoded = ame::shader::gfx10::decodeProgram(prog.code))
                {
                    std::printf("  Disassembly:\n%s\n", ame::shader::gfx10::disassembleProgram(*decoded).c_str());
                }
            }
        }

        return 0;
    }

    const char* encodingName(ame::shader::gfx10::Encoding enc) noexcept
    {
        using E = ame::shader::gfx10::Encoding;
        switch (enc)
        {
        case E::sop2: return "SOP2";
        case E::sopk: return "SOPK";
        case E::sop1: return "SOP1";
        case E::sopc: return "SOPC";
        case E::sopp: return "SOPP";
        case E::smem: return "SMEM";
        case E::vop2: return "VOP2";
        case E::vop1: return "VOP1";
        case E::vopc: return "VOPC";
        case E::vop3: return "VOP3";
        case E::vop3p: return "VOP3P";
        case E::vintrp: return "VINTRP";
        case E::ds: return "DS";
        case E::mubuf: return "MUBUF";
        case E::mtbuf: return "MTBUF";
        case E::mimg: return "MIMG";
        case E::exp: return "EXP";
        case E::flat: return "FLAT";
        case E::global: return "GLOBAL";
        case E::scratch: return "SCRATCH";
        }
        return "?";
    }

    struct ScanStats
    {
        size_t containers_found{0};
        size_t extract_errors{0};
        size_t programs_total{0};
        size_t decode_errors{0};
        size_t total_instructions{0};
        size_t unknown_opcodes{0};

        std::array<size_t, 8> stage_counts{};
        std::array<size_t, 8> stage_wave32{};
        std::array<size_t, 8> stage_wave64{};
        uint32_t max_vgprs{0};
        uint32_t max_sgprs{0};
        uint32_t max_lds_bytes{0};
        size_t programs_with_lds{0};
        size_t programs_with_scratch{0};

        std::map<std::string, size_t> features{};
        std::map<std::string, size_t> encoding_progs{};
        std::map<std::string, size_t> encoding_insts{};
        std::map<std::string, size_t> opcode_progs{};
        std::map<std::string, size_t> opcode_insts{};
        std::map<uint32_t, size_t> root_types{};
        std::map<uint8_t, size_t> resource_types{};
        std::vector<std::string> sample_decode_errors{};

        void mergeFrom(const ScanStats& o)
        {
            containers_found += o.containers_found;
            extract_errors += o.extract_errors;
            programs_total += o.programs_total;
            decode_errors += o.decode_errors;
            total_instructions += o.total_instructions;
            unknown_opcodes += o.unknown_opcodes;
            for (size_t i = 0; i < 8; ++i)
            {
                stage_counts[i] += o.stage_counts[i];
                stage_wave32[i] += o.stage_wave32[i];
                stage_wave64[i] += o.stage_wave64[i];
            }
            max_vgprs = std::max(max_vgprs, o.max_vgprs);
            max_sgprs = std::max(max_sgprs, o.max_sgprs);
            max_lds_bytes = std::max(max_lds_bytes, o.max_lds_bytes);
            programs_with_lds += o.programs_with_lds;
            programs_with_scratch += o.programs_with_scratch;
            for (const auto& [k, v] : o.features) features[k] += v;
            for (const auto& [k, v] : o.encoding_progs) encoding_progs[k] += v;
            for (const auto& [k, v] : o.encoding_insts) encoding_insts[k] += v;
            for (const auto& [k, v] : o.opcode_progs) opcode_progs[k] += v;
            for (const auto& [k, v] : o.opcode_insts) opcode_insts[k] += v;
            for (const auto& [k, v] : o.root_types) root_types[k] += v;
            for (const auto& [k, v] : o.resource_types) resource_types[k] += v;
            for (const auto& e : o.sample_decode_errors)
            {
                if (sample_decode_errors.size() < 10) sample_decode_errors.push_back(e);
            }
        }
    };

    void analyzeContainer(std::span<const uint8_t> dxbc_bytes, ScanStats& st)
    {
        auto c = ame::shader::DxbcContainer::parse(dxbc_bytes);
        if (!c)
        {
            return;
        }
        ++st.containers_found;
        std::string err;
        auto progs = ame::shader::extractXboxPrograms(*c, &err);
        if (!progs)
        {
            ++st.extract_errors;
            return;
        }

        for (const auto& prog : *progs)
        {
            ++st.programs_total;
            const size_t sidx = static_cast<size_t>(prog.stage);
            if (sidx < 8)
            {
                ++st.stage_counts[sidx];
                if (prog.wave32) ++st.stage_wave32[sidx];
                else ++st.stage_wave64[sidx];
            }
            st.max_vgprs = std::max(st.max_vgprs, prog.vgpr_count);
            st.max_sgprs = std::max(st.max_sgprs, prog.sgpr_count);
            st.max_lds_bytes = std::max(st.max_lds_bytes, prog.lds_bytes);
            if (prog.lds_bytes > 0) ++st.programs_with_lds;

            for (const auto& rl : prog.root_layout) ++st.root_types[rl.root_type];
            for (const auto& ur : prog.used_resources) ++st.resource_types[ur.resource_type];

            std::string dec_err;
            auto insts = ame::shader::gfx10::decodeProgram(prog.code, &dec_err);
            if (!insts)
            {
                ++st.decode_errors;
                if (st.sample_decode_errors.size() < 10)
                {
                    st.sample_decode_errors.push_back(std::string(ame::shader::hwStageName(prog.stage)) + ": " +
                                                      dec_err);
                }
                continue;
            }

            std::set<std::string> seen_enc;
            std::set<std::string> seen_op;
            std::set<std::string> seen_feat;

            for (const auto& inst : *insts)
            {
                ++st.total_instructions;
                const std::string ename = encodingName(inst.enc);
                ++st.encoding_insts[ename];
                seen_enc.insert(ename);

                std::string oname = inst.name.empty() ? (ename + "_unknown_0x" + std::to_string(inst.opcode))
                                                      : std::string(inst.name);
                if (inst.name.empty()) ++st.unknown_opcodes;
                ++st.opcode_insts[oname];
                seen_op.insert(oname);

                using E = ame::shader::gfx10::Encoding;
                if (inst.enc == E::scratch) seen_feat.insert("mem:SCRATCH");
                if (inst.enc == E::flat) seen_feat.insert("mem:FLAT");
                if (inst.enc == E::global)
                {
                    seen_feat.insert("mem:GLOBAL");
                    if (inst.saddr == 0x7F) seen_feat.insert("uma:GLOBAL_64bit_vaddr_ptr");
                    else seen_feat.insert("uma:GLOBAL_sgpr_base_plus_voffset");
                }
                if (inst.enc == E::mubuf) seen_feat.insert("mem:MUBUF");
                if (inst.enc == E::mtbuf) seen_feat.insert("mem:MTBUF");
                if (inst.enc == E::smem) seen_feat.insert("mem:SMEM");
                if (inst.enc == E::mimg) seen_feat.insert("mem:MIMG");
                if (inst.enc == E::ds) seen_feat.insert("mem:DS_LDS");
                if (inst.enc == E::vop3p) seen_feat.insert("alu:VOP3P_packed16");

                if (oname.find("bvh") != std::string::npos) seen_feat.insert("hw:RAY_TRACING_BVH");
                if (oname.find("atomic") != std::string::npos)
                {
                    seen_feat.insert("mem:ANY_ATOMIC");
                    if (inst.enc == E::global || inst.enc == E::flat) seen_feat.insert("mem:GLOBAL_FLAT_ATOMIC");
                    if (inst.enc == E::mubuf) seen_feat.insert("mem:MUBUF_ATOMIC");
                    if (inst.enc == E::mimg) seen_feat.insert("mem:IMAGE_ATOMIC");
                    if (inst.enc == E::smem) seen_feat.insert("mem:SMEM_ATOMIC");
                }
                if (oname.starts_with("ds_") && oname.find("_rtn") != std::string::npos)
                    seen_feat.insert("mem:DS_LDS_ATOMIC");
                if (oname.find("readfirstlane") != std::string::npos) seen_feat.insert("wave:readfirstlane_waterfall");
                if (oname.find("readlane") != std::string::npos || oname.find("writelane") != std::string::npos)
                    seen_feat.insert("wave:readlane_writelane");
                if (oname.find("permlane") != std::string::npos) seen_feat.insert("wave:permlane16");
                if (oname == "ds_swizzle_b32" || oname == "ds_bpermute_b32" || oname == "ds_permute_b32")
                    seen_feat.insert("wave:ds_swizzle_permute");
                if (oname.find("mbcnt") != std::string::npos) seen_feat.insert("wave:mbcnt");
                if (oname.find("wqm") != std::string::npos || oname.find("quadmask") != std::string::npos)
                    seen_feat.insert("wave:quad_wqm");
                if (oname.find("movrel") != std::string::npos) seen_feat.insert("reg:movrel_indexed_vgpr_sgpr");
                if (oname.find("_f16") != std::string::npos || oname.find("_d16") != std::string::npos)
                    seen_feat.insert("type:FP16_or_D16");
                if (oname.find("_f64") != std::string::npos) seen_feat.insert("type:FP64");
                if (oname.find("_i64") != std::string::npos || oname.find("_u64") != std::string::npos)
                    seen_feat.insert("type:INT64");
                if (oname == "s_sendmsg" || oname == "s_sendmsghalt") seen_feat.insert("hw:s_sendmsg");
                if (oname == "s_barrier") seen_feat.insert("sync:s_barrier");
                if (oname == "s_call_b64" || oname == "s_swappc_b64") seen_feat.insert("cf:subroutine_call");
                if (oname == "s_setpc_b64") seen_feat.insert("cf:s_setpc_b64");
                if (oname.starts_with("image_sample")) seen_feat.insert("img:sample");
                if (oname.starts_with("image_gather4")) seen_feat.insert("img:gather4");
                if (oname.starts_with("image_load")) seen_feat.insert("img:load");
                if (oname.starts_with("image_store")) seen_feat.insert("img:store");
                if (oname == "image_msaa_load") seen_feat.insert("img:msaa_load");
                if (oname == "image_get_lod") seen_feat.insert("img:get_lod");
                if (oname == "image_get_resinfo") seen_feat.insert("img:get_resinfo");
                if (oname.find("dot2") != std::string::npos || oname.find("dot4") != std::string::npos ||
                    oname.find("dot8") != std::string::npos)
                    seen_feat.insert("alu:dot_product");

                if ((inst.enc == E::vop1 || inst.enc == E::vop2 || inst.enc == E::vopc) && inst.word_count >= 2)
                {
                    const uint32_t src0 = inst.words[0] & 0x1FFu;
                    if (src0 == 0xF9u) seen_feat.insert("wave:SDWA");
                    if (src0 == 0xFAu) seen_feat.insert("wave:DPP16");
                    if (src0 == 0xE9u || src0 == 0xEAu) seen_feat.insert("wave:DPP8");
                }
            }

            if (seen_feat.count("mem:SCRATCH")) ++st.programs_with_scratch;
            for (const auto& e : seen_enc) ++st.encoding_progs[e];
            for (const auto& o : seen_op) ++st.opcode_progs[o];
            for (const auto& f : seen_feat) ++st.features[f];
        }
    }

    int cmdScanShaders(int argc, char** argv)
    {
        std::vector<std::vector<uint8_t>> jobs;
        for (int a = 2; a < argc; ++a)
        {
            const std::filesystem::path p = argv[a];
            std::string err;
            auto buf = ame::dev::readWholeFile(p, &err);
            if (!buf)
            {
                std::fprintf(stderr, "error: %s\n", err.c_str());
                return 1;
            }
            auto found = ame::dev::collectDxbcContainers(*buf);
            for (auto& s : found)
            {
                jobs.push_back(std::move(s.dxbc));
            }
            std::printf("Loaded %s: %zu DXBC containers\n", p.filename().string().c_str(), found.size());
        }

        const unsigned hw_threads = std::max(1u, std::thread::hardware_concurrency());
        std::atomic<size_t> next_idx{0};
        std::vector<ScanStats> per_thread(hw_threads);
        std::vector<std::thread> workers;
        workers.reserve(hw_threads);
        for (unsigned t = 0; t < hw_threads; ++t)
        {
            workers.emplace_back([&, t]() {
                auto& local = per_thread[t];
                for (;;)
                {
                    const size_t idx = next_idx.fetch_add(16, std::memory_order_relaxed);
                    if (idx >= jobs.size()) break;
                    const size_t end = std::min(idx + 16, jobs.size());
                    for (size_t j = idx; j < end; ++j)
                    {
                        analyzeContainer(jobs[j], local);
                    }
                }
            });
        }
        for (auto& w : workers) w.join();

        ScanStats total{};
        for (const auto& ls : per_thread) total.mergeFrom(ls);

        std::printf("\n=== SHADER HARDWARE COVERAGE CENSUS ===\n");
        std::printf("  DXBC containers parsed: %zu (extract errors: %zu)\n", total.containers_found, total.extract_errors);
        std::printf("  Native GFX10 programs:  %zu (decode errors: %zu)\n", total.programs_total, total.decode_errors);
        std::printf("  Total instructions:     %zu (unknown opcodes: %zu)\n", total.total_instructions,
                    total.unknown_opcodes);
        std::printf("  Unique opcodes used:    %zu\n", total.opcode_progs.size());
        std::printf("  Max VGPRs / SGPRs:      %" PRIu32 " / %" PRIu32 "\n", total.max_vgprs, total.max_sgprs);
        std::printf("  Max LDS bytes:          %" PRIu32 " (programs using LDS: %zu)\n", total.max_lds_bytes,
                    total.programs_with_lds);
        std::printf("  Programs using SCRATCH: %zu\n", total.programs_with_scratch);

        std::printf("\nStages & Wave Modes:\n");
        static constexpr const char* kStageNames[8] = {"LS", "HS", "ES", "GS", "VS", "PS", "MS", "CS"};
        for (size_t i = 0; i < 8; ++i)
        {
            if (total.stage_counts[i] > 0)
            {
                std::printf("  %-4s  total=%6zu   wave32=%6zu   wave64=%6zu\n", kStageNames[i], total.stage_counts[i],
                            total.stage_wave32[i], total.stage_wave64[i]);
            }
        }

        auto pct = [&](size_t n) -> double {
            return total.programs_total ? (100.0 * static_cast<double>(n) / static_cast<double>(total.programs_total))
                                        : 0.0;
        };

        std::printf("\nHardware Features (by program count):\n");
        for (const auto& [feat, cnt] : total.features)
        {
            std::printf("  %-36s  %6zu  (%5.1f%%)\n", feat.c_str(), cnt, pct(cnt));
        }

        std::printf("\nEncodings:\n");
        for (const auto& [enc, cnt] : total.encoding_progs)
        {
            std::printf("  %-10s  programs=%6zu (%5.1f%%)   instructions=%10zu\n", enc.c_str(), cnt, pct(cnt),
                        total.encoding_insts[enc]);
        }

        std::vector<std::pair<std::string, size_t>> top_ops(total.opcode_progs.begin(), total.opcode_progs.end());
        std::sort(top_ops.begin(), top_ops.end(), [](const auto& a, const auto& b) {
            return a.second != b.second ? a.second > b.second : a.first < b.first;
        });
        std::printf("\nTop 60 Opcodes (out of %zu unique):\n", top_ops.size());
        for (size_t i = 0; i < std::min<size_t>(60, top_ops.size()); ++i)
        {
            const auto& [op, cnt] = top_ops[i];
            std::printf("  %2zu. %-32s  progs=%6zu (%5.1f%%)  insts=%9zu\n", i + 1, op.c_str(), cnt, pct(cnt),
                        total.opcode_insts[op]);
        }

        if (!total.sample_decode_errors.empty())
        {
            std::printf("\nSample Decode Errors:\n");
            for (const auto& e : total.sample_decode_errors)
            {
                std::printf("  - %s\n", e.c_str());
            }
        }
        return 0;
    }

#ifdef AME_HAS_RDNA2_ORACLE
    int cmdOracleSmoke()
    {
        ame::rdna2_oracle::DispatchSpec spec{};
        spec.name = "ame_cli_oracle_smoke";
        spec.gfx10_code = {
            0x34020082u,              // v_lshlrev_b32_e32 v1, 2, v0
            0xDC308000u, 0x02000001u, // global_load_dword v2, v1, s[0:1]
            0xBF8C3F70u,              // s_waitcnt vmcnt(0)
            0x4A040404u,              // v_add_nc_u32_e32 v2, s4, v2
            0xDC708000u, 0x00020201u, // global_store_dword v1, v2, s[2:3]
            0xBF8C3F70u,              // s_waitcnt vmcnt(0)
            0xBF810000u,              // s_endpgm
        };
        spec.compile_opts.workgroup_size = {32, 1, 1};
        spec.compile_opts.wave32 = true;
        spec.compile_opts.user_sgprs = 8;
        spec.compile_opts.tgid_x_en = true;
        spec.grid_size = {1, 1, 1};
        spec.params = {0x100u, 0u, 0u, 0u};
        spec.output_dword_count = 32;
        spec.vgpr_count = 16;
        spec.sgpr_count = 16;
        spec.input_dwords.resize(32);
        for (uint32_t i = 0; i < 32; ++i)
        {
            spec.input_dwords[i] = 0x1000u + i;
        }

        const auto res = ame::rdna2_oracle::validateComputeShader(spec);

        std::printf("RDNA2 Oracle Smoke Test (%s):\n", spec.name.c_str());
        std::printf("  Bare-metal HW (Radeon): %s\n", res.hw_ok ? "OK" : "FAIL");
        std::printf("  Translated SPIR-V (Vulkan):  %s\n", res.vk_ok ? "OK" : "FAIL");
        std::printf("  Bit-for-bit Match:           %s\n", res.exact_match ? "EXACT MATCH" : "MISMATCH");

        if (!res.error.empty())
        {
            std::printf("  Error: %s\n", res.error.c_str());
        }

        if (!res.exact_match && res.mismatch_count > 0)
        {
            std::printf("  Mismatches: %zu (first at [%zu]: hw=0x%08" PRIX32 " vk=0x%08" PRIX32 ")\n",
                        res.mismatch_count, res.first_mismatch_index, res.hw_first_mismatch, res.vk_first_mismatch);
        }

        if (res.hw_ok && res.vk_ok && res.exact_match && res.hw_output.size() >= 4)
        {
            std::printf("  Sample outputs: [0]=0x%08" PRIX32 " [1]=0x%08" PRIX32 " [2]=0x%08" PRIX32
                        " [31]=0x%08" PRIX32 "\n",
                        res.hw_output[0], res.hw_output[1], res.hw_output[2], res.hw_output[31]);
        }

        return (res.hw_ok && res.vk_ok && res.exact_match) ? 0 : 1;
    }
#endif
} // namespace

int main(int argc, char** argv)
{
    if (argc < 2)
    {
        printUsage(argc > 0 ? argv[0] : "ame-cli");
        return 1;
    }

    const std::string_view cmd = argv[1];
    if (cmd == "-h" || cmd == "--help")
    {
        printUsage(argv[0]);
        return 0;
    }

    if (cmd == "inspect")
    {
        if (argc != 3)
        {
            std::fprintf(stderr, "usage: %s inspect <pe_path>\n", argv[0]);
            return 1;
        }
        return cmdInspect(argv[2]);
    }

    if (cmd == "census")
    {
        if (argc != 3)
        {
            std::fprintf(stderr, "usage: %s census <pe_path>\n", argv[0]);
            return 1;
        }
        return cmdCensus(argv[2]);
    }

    if (cmd == "shader-info")
    {
        if (argc != 3)
        {
            std::fprintf(stderr, "usage: %s shader-info <dxbc_path>\n", argv[0]);
            return 1;
        }
        return cmdShaderInfo(argv[2]);
    }

    if (cmd == "scan-shaders")
    {
        if (argc < 3)
        {
            std::fprintf(stderr, "usage: %s scan-shaders <path...>\n", argv[0]);
            return 1;
        }
        return cmdScanShaders(argc, argv);
    }

    if (cmd == "validate-shaders")
    {
        return ame::dev::cmdValidateShaders(argc, argv);
    }

    if (cmd == "diff-shaders")
    {
        return ame::dev::cmdDiffShaders(argc, argv);
    }

    if (cmd == "time-shaders")
    {
        return ame::dev::cmdTimeShaders(argc, argv);
    }

    if (cmd == "diff-rt")
    {
        return ame::dev::cmdDiffRt(argc, argv);
    }

    if (cmd == "diff-graphics")
    {
        return ame::dev::cmdDiffGraphics(argc, argv);
    }

    if (cmd == "replay-bink")
    {
        return ame::dev::cmdReplayBink(argc, argv);
    }

#ifdef AME_HAS_BENCH_SHADERS
    if (cmd == "bench-shaders")
    {
        return ame::dev::cmdBenchShaders(argc, argv);
    }
#endif

    if (cmd == "oracle-smoke")
    {
#ifdef AME_HAS_RDNA2_ORACLE
        return cmdOracleSmoke();
#else
        std::fprintf(stderr, "error: ame-cli was built without RDNA2 hardware oracle support\n");
        return 1;
#endif
    }

    std::fprintf(stderr, "error: unknown command '%s'\n\n", argv[1]);
    printUsage(argv[0]);
    return 1;
}
