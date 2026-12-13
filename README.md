# NEXIOR 0.2 model files

Place the GGUF files directly in this folder. The application expects these exact file names:

| UI choice | GGUF file | Ollama model tag |
|---|---|---|
| NEXIOR 0.2 FLASH | `NEXIOR_0.2_FLASH.gguf` | `nexior_0.2_flash` |
| NEXIOR-0.2 | `NEXIOR-0.2.gguf` | `nexior-0.2` |
| NEXIOR Ultimate | `NEXIOR_0.2_ULTIMATE.gguf` | `nexior_0.2_ultimate` |

FLASH is planned as a 0.8B model. The exact Ultimate model is intentionally not locked: choose 18B or 30B later, then place its GGUF under the Ultimate filename above.

Model weights are not included in the source ZIP. The application checks Ollama's `/api/tags` endpoint and marks a model ready only when its corresponding Ollama tag exists.
