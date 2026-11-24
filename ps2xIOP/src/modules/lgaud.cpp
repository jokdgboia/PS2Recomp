#include "module_factories.h"
#include "rpc_reply.h"

#include <array>
#include <cstdint>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

// Stand-in for Logitech's USB headset driver (lgaud.irx, RPC server 0x50494C42).
// The real IRX needs the USB host driver, which cannot find a controller here,
// so both unload at start-up; games that call lgAudInit (Manhunt) then retry
// sceSifBindRpc forever. This answers like a PS2 with no headset plugged in:
// the init call reports driver version 1.9.2 (what liblgaud.a 1.9.2 checks
// for) and every other call gets an all-zero reply (no devices, no data).
namespace ps2x::iop::detail
{
    namespace
    {
        constexpr uint32_t kLgaudSid = 0x50494C42u;
        constexpr uint32_t kRpcInit = 0x10u;
        constexpr uint32_t kReportedVersion = 0x01090200u;   // 1.9.2
        constexpr uint32_t kMaxLogs = 24u;

        class LgaudService final : public IopService
        {
        public:
            explicit LgaudService(IopHost &host)
                : m_host(host)
            {
            }

            [[nodiscard]] std::string_view name() const override
            {
                return "lgaud";
            }

            [[nodiscard]] std::span<const uint32_t> sids() const override
            {
                return kSids;
            }

            [[nodiscard]] bool alwaysActive() const override
            {
                return true;
            }

            void reset() override
            {
                std::lock_guard<std::mutex> lock(m_mutex);
                m_calls = 0u;
            }

            [[nodiscard]] RpcResult handleRpc(const RpcRequest &request) override
            {
                RpcResult result;
                if (request.sid != kLgaudSid)
                    return result;
                result.handled = true;
                result.resultAddress = request.receive.address;

                bool log = false;
                {
                    std::lock_guard<std::mutex> lock(m_mutex);
                    log = m_calls++ < kMaxLogs;
                }
                if (log)
                {
                    std::ostringstream message;
                    message << "[LGAUD:HLE] rpc=0x" << std::hex << request.function
                            << " send=0x" << request.send.size << " recv=0x" << request.receive.size
                            << " (no headset)";
                    m_host.log(LogLevel::Info, message.str());
                }

                if (request.receive.address == 0u || request.receive.size < sizeof(uint32_t))
                    return result;
                std::vector<uint32_t> reply(request.receive.size / sizeof(uint32_t), 0u);
                if (request.function == kRpcInit && reply.size() > 2u)
                    reply[2] = kReportedVersion;
                (void)writeRpcWords(m_host, request.receive, reply);
                return result;
            }

            void appendDebugMetrics(std::vector<DebugMetric> &metrics) const override
            {
                std::lock_guard<std::mutex> lock(m_mutex);
                metrics.push_back({"calls", m_calls, false});
            }

        private:
            inline static constexpr std::array<uint32_t, 1> kSids{kLgaudSid};

            IopHost &m_host;
            mutable std::mutex m_mutex;
            uint64_t m_calls = 0u;
        };
    }

    std::unique_ptr<IopService> createLgaudService(IopHost &host)
    {
        return std::make_unique<LgaudService>(host);
    }
}
