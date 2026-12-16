# `vanity`

A *bLaZinGlY fAsT* tool for grinding vanity addresses on Solana.

## 1) What

Typically, solana developers wishing to obtain a vanity address for their program or token grind out ed25519 keypairs and sign off on a `SystemInstruction::CreateAccount` instruction. However, by using `SystemInstruction::CreateAccountWithSeed`, developers can bypass ed25519 and get extreme speedups on address searches. Although not as generic, this method covers many use cases.

## Install

By default, vanity compiles for cpu:

```bash
cargo install vanity
```

To compile for an NVIDIA gpu (CUDA) — requires the CUDA toolkit (`nvcc`) on the build machine:

```bash
cargo install vanity --features=gpu
```

By default the CUDA build emits code for several architectures (Turing through Ada) plus a PTX fallback. For a faster, targeted build set `VANITY_CUDA_ARCH` to your GPU's compute capability — e.g. `86` for an RTX 3090, `89` for an RTX 4090, `80` for an A100, `90` for an H100:

```bash
VANITY_CUDA_ARCH=86 cargo install vanity --features=gpu
```

If a launch prints `no kernel image is available for execution on the device`, the binary was built without your GPU's architecture — rebuild with the right `VANITY_CUDA_ARCH`.

Keypair CUDA builds use a width-16 affine comb table by default (~45 MB, fits in an RTX 4090's 72 MB L2 cache, ~865M keys/s on a 4090). Wider tables do fewer additions per scalar; `VANITY_COMB_WIDTH` accepts 5 through 16.

On Apple Silicon, build the native Metal backend:

```bash
cargo install vanity --features=metal
```

Metal kernels compile at runtime with the system Metal framework (macOS only). This is the fast ed25519 and ML-DSA-44 path on Apple GPUs.

On other machines without CUDA (AMD / Intel, or no NVIDIA driver), build the OpenCL backend instead:

```bash
cargo install vanity --features=opencl
```

The OpenCL backend needs only an OpenCL 1.2 ICD loader and headers at build time (`-lOpenCL` on Linux, the system `OpenCL.framework` on macOS); kernels are compiled at runtime for whatever device is present. It exposes the same CLI and `--num-gpus` flag as the CUDA build. The GPU backends are mutually exclusive — if more than one feature is enabled, `metal` is used, otherwise `opencl`, otherwise CUDA.

If you don't have a GPU, consider using [vast.ai](https://cloud.vast.ai/?ref_id=126830). Pls use this referral link so that I can keep using GPUs.

## Usage

vanity grinds five kinds of vanity output. All five share the same mining flags (`--num-cpus`, `--num-gpus`, `--count`, and for pattern grinds `--max-count`) described in [Common options](#common-options).

| Command | Produces | How the address is derived | Speed |
| --- | --- | --- | --- |
| [`grind`](#grind-a-vanity-seed) | a **seed** for `CreateAccountWithSeed` | `base58(SHA256(base ‖ seed ‖ owner))` | fastest (SHA-256 only) |
| [`grind-keypair`](#grind-a-vanity-keypair) | an **ed25519 keypair** | `base58(ed25519_pubkey(seed))` | slower (ed25519 per attempt) |
| [`grind-doppler`](#grind-a-doppler-keypair) | an **ed25519 keypair** with sign-extendable segments | `ed25519_pubkey(seed)`, matched on bytes | slower (ed25519 per attempt) |
| [`grind-mldsa44`](#grind-a-vanity-ml-dsa-44-keypair) | a post-quantum **ML-DSA-44 seed** (SIMD-0759) | `base58(PDA("typed-signer" ‖ 0x01 ‖ SHA256(pk), bump))` | fast (256 bumps per keygen by default) |
| [`grind-mldsa44-doppler`](#grind-a-doppler-ml-dsa-44-keypair) | an **ML-DSA-44 seed** with sign-extendable segments | SIMD-0759 typed-signer address, matched on bytes | fast (256 bumps per keygen by default) |

Run `vanity <command> --help` for the full flag list.

### Grind a vanity seed

`grind` is the fast path. Instead of searching ed25519 keypairs, it searches
*seeds* for `SystemInstruction::CreateAccountWithSeed`, whose resulting address
is `Pubkey::create_with_seed(base, seed, owner) = base58(SHA256(base ‖ seed ‖ owner))`.
No ed25519 is involved, so it's dramatically faster — but the account is
controlled by `base` (the signer), not by a standalone keypair.

You supply the `--base` pubkey (the signer for the create instruction), the
program `--owner`, and one or more `--pattern`s to match (base58). A pubkey
hits if it matches **any** pattern; the grind stops after `--count` hits of
**each** pattern. While a harder pattern is still short of `--count`, easier
kinds keep collecting up to `--max-count` (default: `--count`). `...` splits
prefix and suffix (`.` is not in base58):

```bash
vanity grind \
  --base <YOUR_WALLET_PUBKEY> \
  --owner BPFLoaderUpgradeab1e11111111111111111111111 \
  --pattern abc... \
  --num-gpus 1

# several targets in one run (continues until each has --count hits):
vanity grind \
  --base <YOUR_WALLET_PUBKEY> \
  --owner BPFLoaderUpgradeab1e11111111111111111111111 \
  --pattern Cavey...CooL \
  --pattern Harmonic... \
  --num-gpus 1
```

The match line reports the resulting address and the 16-character seed:

```text
gpu 0 match: abcJvoUM9mcmHewxCumNuG8sQGM3u51QB8Wi1RVmats in 0.603s
out seed = [...] -> JcZmEdyCAWJ7q9XI
```

Recompute the address from a `base`/`owner`/`seed` at any time with `verify`:

```bash
vanity verify \
  --base <YOUR_WALLET_PUBKEY> \
  --owner BPFLoaderUpgradeab1e11111111111111111111111 \
  --seed JcZmEdyCAWJ7q9XI
```

To use the seed on-chain, pass it to `create_account_with_seed` (the resulting
address is the `to_pubkey`):

```rust
pub fn create_account_with_seed(
    from_pubkey: &Pubkey,
    // this is the resulting address, obtained via Pubkey::create_with_seed
    to_pubkey: &Pubkey,
    base: &Pubkey,
    seed: &str,
    lamports: u64,
    space: u64,
    owner: &Pubkey,
) -> Instruction
```

### Grind a vanity keypair

`grind-keypair` searches genuine ed25519 keypairs whose **public key** matches
any `--pattern` (same `Prefix...Suffix` syntax as `grind`), and keeps going
until `--count` hits of each pattern (extras of an easy kind are kept up
to `--max-count`). This is the classic
"vanity wallet/mint" case: the result is a standalone keypair you can sign
with. It's slower than `grind` because each attempt computes an ed25519 scalar
multiplication. The CPU path uses a batched custom ed25519 implementation
(AVX-512 IFMA or AVX2 on x86, 4-lane NEON on Apple Silicon); GPUs use the CUDA/OpenCL/Metal keypair kernels.

```bash
vanity grind-keypair --pattern bob...xyz --num-gpus 1
vanity grind-keypair --pattern Cavey...CooL --pattern Harmonic... --num-gpus 1
```

On a match it prints the public key, the seed (hex), and a Solana-compatible
keypair JSON array you can save to a file and use with the CLI / SDK:

```text
gpu 0 match: bob... in 0.4s
pubkey:   bob...xyz
seed hex: 68e36f80...
keypair json (solana-compatible): [104, 227, 111, ...]
```

Add `--case-insensitive` to match the prefix/suffix ignoring case (except `L`,
which has no lowercase form in base58).

### Grind a doppler keypair

`grind-doppler` searches ed25519 keypairs whose **public key** packs into
sign-extendable 32-bit immediates — useful in sBPF / VM contexts where a 64-bit
key segment that sign-extends from an `i32` can be compared with a cheaper
immediate instruction. (Inspired by
[doppler-keygen](https://github.com/blueshift-gg/doppler-keygen).)

The 32-byte pubkey is split into four 8-byte segments. A segment is
*sign-extendable* when its low 4 bytes form a little-endian `i32` and its high
4 bytes are that value's sign extension:

- bit 31 clear (positive `i32`): high 4 bytes are `00 00 00 00`
- bit 31 set (negative `i32`): high 4 bytes are `FF FF FF FF`

`--segments N` (1–4) requires **at least N** of the four segments to be
sign-extendable. Each segment matches with probability 2⁻³², so `--segments 1`
needs ~1 billion keypairs (seconds-to-minutes on a GPU) while `N ≥ 2` is
exponentially rarer.

```bash
# any one segment
vanity grind-doppler --segments 1 --num-gpus 1

# require two sign-extendable segments
vanity grind-doppler --segments 2 --num-gpus 1
```

On a match it prints the keypair (with Solana-compatible JSON array, same as
`grind-keypair`) plus a per-segment breakdown including the assembly `.equ`
constants for each segment:

```text
gpu 0 match: Gyqq...SrPP in 0.4s
pubkey:   Gyqq...SrPP
seed hex: a58004d0...
doppler: 1/4 sign-extendable segment(s)
  seg 0 (bytes 0-7):  0x2a768d76fb0b6fed (not sign-extendable)  =>  .equ EXPECTED_KEY_0, 0x2a768d76fb0b6fed
  seg 1 (bytes 8-15): imm32 149357322 (0x08e7030a)              =>  .equ EXPECTED_KEY_1, 0x08e7030a
  ...
```

### Grind a vanity ML-DSA-44 keypair

`grind-mldsa44` searches FIPS 204 **ML-DSA-44** (`KeyGen_internal(ξ)`) keypairs whose Solana SIMD-0759 **typed-signer address** matches any `--pattern` (same `Prefix...Suffix` syntax as `grind`):

```text
pk_hash = SHA256(pk[0..1312])
address = SHA256("typed-signer" ‖ 0x01 ‖ pk_hash ‖ bump ‖ 0x00*32 ‖ "ProgramDerivedAddress")
```

where `address` must be **off the Ed25519 curve** (a valid PDA).

- **Default (non-canonical — any off-curve bump `0..=255`)**: sweeps all 256 bumps per ML-DSA-44 keygen (~128 valid off-curve addresses per keygen), making it **~2.5× faster time-to-find than Ed25519 `grind-keypair`** on an RTX 4090.
- **Canonical (`--canonical-bump`)**: requires the largest valid off-curve bump (wallet-preferred, ~1 valid address per keygen).

```bash
vanity grind-mldsa44 --pattern cavey...
vanity grind-mldsa44 --pattern Cavey...CooL --case-insensitive
vanity grind-mldsa44 --pattern cavey... --canonical-bump
```

On a match it prints the address, `bump`, whether the bump is canonical, and writes the 32-byte FIPS 204 seed `ξ` as a flat JSON byte array to `./<ADDRESS>.json` (mode `0600`).

### Grind a doppler ML-DSA-44 keypair

`grind-mldsa44-doppler` searches ML-DSA-44 keypairs whose SIMD-0759 typed-signer address contains at least `--segments N` (`1..=4`) sign-extendable 32-bit segments (same segment rules as `grind-doppler`), with optional `--canonical-bump`:

```bash
vanity grind-mldsa44-doppler --segments 1
vanity grind-mldsa44-doppler --segments 1 --canonical-bump
```

### Common options

| Flag | Applies to | Default | Meaning |
| --- | --- | --- | --- |
| `--num-cpus <N>` | all | `0` (= all logical cores) | CPU mining threads |
| `--num-gpus <N>` | all (GPU builds only) | all detected | GPUs to mine on |
| `--count <N>` | `grind`, `grind-keypair`, `grind-mldsa44` | `1` | stop once **every** `--pattern` has N matches |
| `--max-count <N>` | `grind`, `grind-keypair`, `grind-mldsa44` | `--count` | keep saving each `--pattern` up to N while waiting; then drop that kind from the search |
| `--count <N>` | `grind-doppler`, `grind-mldsa44-doppler` | `1` | stop after N matching keypairs |
| `--case-insensitive` | `grind`, `grind-keypair`, `grind-mldsa44` | off | match patterns ignoring case |
| `--pattern` | `grind`, `grind-keypair`, `grind-mldsa44` | — | repeatable `Prefix...Suffix` / `Prefix...` / `...Suffix`; a hit matches any unfilled kind |
| `--segments <1-4>` | `grind-doppler`, `grind-mldsa44-doppler` | `1` | sign-extendable segments required |
| `--canonical-bump` | `grind-mldsa44`, `grind-mldsa44-doppler` | off | require the largest off-curve PDA bump instead of any valid bump in `0..=255` |

To run purely on CPU (no GPU), build without a GPU feature, or pass `--num-gpus 0`.

## Contributions

yes

## Performance

Approximate single-device throughput:

| Backend | Device | seeds/s | keypairs/s |
| --- | --- | --- | --- |
| CPU    | AMD EPYC 9275F (48 threads, AVX-512 IFMA) | ~201 M | ~33 M |
| CUDA   | RTX 4090   | ~13.4 B | ~865 M |
| OpenCL | Apple Silicon | ~315 M  | ~15 M  |
| Metal  | Apple M5 Pro (20 GPU cores) | unmeasured | ~36 M |

Metal keypair throughput is `grind-doppler` on this machine (`--num-gpus 1 --num-cpus 1`): about 36M keys/s, versus about 13M keys/s for the OpenCL backend on the same GPU. The kernel is a width-12 affine comb stored as 128-byte records (one cache line per table entry). `fe_mul`, `fe_sq`, and the 32-byte SHA-512 stay real calls so their temporaries do not spill the comb.

`grind` is far faster because each attempt is just a SHA-256 hash. Keypair modes (`grind-keypair`/`grind-doppler`) perform full sha512 and ed25519 scalar multiplication per attempt. Throughput scales roughly linearly with `--num-gpus`.

#### ML-DSA-44 (`grind-mldsa44` / `grind-mldsa44-doppler`)

Approximate single-device throughput in **valid (off-curve) addresses/s** (directly comparable to Ed25519 `keypairs/s` above). In default **non-canonical** mode, all 256 PDA bumps are swept per keygen; ~50% of bumps land off-curve, so the valid address rate shown below is half the raw bump hash rate reported by the CLI:

| Backend | Device | non-canonical (addresses/s) | canonical (addresses/s) |
| --- | --- | --- | --- |
| CUDA | RTX 4090 | ~2.23 B | ~25.7 M |
| CPU (AVX2 + SHA-NI) | AMD EPYC 7532 (30 threads) | ~85 M | ~1.04 M |
| CPU (AVX-512) | AMD EPYC 9275F (48 threads) | ~584 M | ~7.51 M |
| CPU (SSE) | AMD EPYC 9275F (48 threads, SSE4.1 + SHA-NI) | ~135 M | ~1.35 M |
| CPU (NEON + SHA-3/SHA-2) | Apple M4 Max (16 threads) | ~83 M | ~1.12 M |
| Metal | Apple M4 Max (40 GPU cores) | ~227 M | ~2.87 M |
| OpenCL | TODO | TODO | TODO |

On an RTX 4090, `grind-mldsa44` in default non-canonical mode (~2.23 B addresses/s/GPU) is ~2.5× faster time-to-find than Ed25519 `grind-keypair` (~887 M keys/s/GPU) because each ML-DSA-44 keygen amortizes across all 256 PDA bumps. On 2× RTX 4090 + 30× EPYC 7532 CPUs, sustained throughput reaches ~4.55 B valid addresses/s (non-canonical) and ~52.5 M addresses/s (`--canonical-bump`).


## Acknowledgements, External Libraries

- The sha2 implementation used in this library is taken from [here](https://github.com/mochimodev/cuda-hashing-algos), which is in the public domain.
- The base58 encoding implementation is taken from firedancer with heavy modifications for use in cuda & case insensitive encodings, licensed under APACHE-2.0
