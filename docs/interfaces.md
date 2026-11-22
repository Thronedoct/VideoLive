# Incremental interfaces

The sixteen incremental configurations in the benchmark use the following media inputs and state mechanisms. The core protocol records a timestamped public answer after each decision. See the [results](../results/core400.csv) for the companion causal-prefix configurations.

| System | Entry point | Inputs | Temporal state | Adapter |
| --- | --- | --- | --- | --- |
| MiniCPM-o | official streaming prefill and generation entry points | audio, video, text | persistent official streaming state with speculative rollback on silence | timestamped media delivery and public-action recording |
| MMDuet2 | official `ProactiveInferenceClient.inference` | video, text | official client owns conversation history, KV state, masks, and generation | adapter delegates inference; history and KV remain client-owned |
| OmniLive | official `Session` and `Model` process/query path | video, text | committed segments plus replaceable active segment; reactive query at tick | one-frame delivery with memory acknowledgement through the official query path |
| JoyAI-VL-Interaction | released OpenAI-compatible server session | video, text | server-side session state with one causal frame per turn | public silence and response tokens mapped to WAIT and state updates |
| Aero Realtime | released `run_aero.py` real-time path | audio, video, text | aligned persistent audio-video session with lexical-burst emission | completed lexical bursts sampled on the common decision clock |
| StreamOPD-4B | released recent-window streaming path | video, text | four-frame causal window with spatio-temporal cue gating | one response per native update; intervening ticks carry the state |
| ThinkStream-3B | released watch–think–speak inference path | video, text | persistent dynamic KV state with a private thinking branch | content after the response marker becomes the public update |
| VST-7B | released streaming worker | video, text | streaming thought memory updated with arriving frames | current-memory query exposed on each native update |
| StreamingVLM | released persistent-KV inference path | video, text | incremental visual KV with cached prefix state | one streaming response exposed per native update |
| InfiniteVL | released streaming-inference path | video, text | persistent recurrent state with a cloned query cache | branch query reads a clone of the current state; the main cache persists |
| StreamForest | released online-video evaluation path | video, text | causal-prefix event memory with local-window tokens | query-conditioned memory response exposed as the public update |
| Mage-VL | released `inference_streaming.py` path | video, text | chronological segment gate with generation on selected segments | StreamMind emissions aligned to the common clock and mapped to public updates |
| LiveStarPro | released Pro streaming-inference path | video, text | ShortTermMemory with recursive event-tree retrieval | causal frame delivery with proactive captions and answers mapped to public updates |
| MOSS-VL-Realtime | released online-inference path | video, text | persistent text KV and cumulative visual cross-attention KV | timestamped causal frames with silence and lexical responses mapped to public actions |
| Qwen3.5-Omni-Flash-Realtime | Realtime WebSocket session | audio, video, text | persistent audio-video session; manually triggered text responses | causal media chunks advance between responses; probe queries replay media in a fresh session |
| Qwen3.8-Omni-Flash-Realtime | Realtime WebSocket session | audio, video, text | persistent audio-video session; manually triggered text responses | causal media chunks advance between responses; probe queries replay media in a fresh session |
