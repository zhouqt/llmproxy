#!/bin/sh
# Shared TPM PCR policy for the deploy scripts and the container image.
#
# Sourced only: this file defines PARENT, PCR_LIST and current_pcrs() and
# has no side effects beyond those definitions. Callers source it from
# their own directory so they work regardless of the caller's cwd.

# The persistent parent. Every chunk is sealed under it, and the
# container unseals under it too -- tpm2_createprimary derives a
# different sensitive seed on every run, so a primary created at
# container start cannot unseal a blob sealed under an earlier one.
PARENT=0x81000001

# The PCRs the sealed objects are bound to: 0 = firmware code,
# 7 = Secure Boot policy. See docs/tpm-sealed-secrets-deploy.md.
PCR_LIST="sha256:0,7"

# The current values of the PCRs the policy is bound to, normalized to
# one "sha256:<index>=<hex>" line per PCR, sorted by index.
#
# tpm2_pcrread prints a different layout in different tpm2-tools
# releases ("    0 : 0xABCD", "  0=0xabcd", "sha256:0=0xabcd"), and
# the seal is made with the host's tools while the unseal runs with
# the image's, so the two outputs cannot be compared raw. Both sides
# normalize to the same shape before comparing.
current_pcrs() {
    command -v tpm2_pcrread > /dev/null 2>&1 || return 0
    tpm2_pcrread "$PCR_LIST" 2>/dev/null | awk '
        {
            if (match($0, /0x[0-9A-Fa-f]+/)) {
                val = substr($0, RSTART, RLENGTH)
                pre = substr($0, 1, RSTART - 1)
                if (match(pre, /[0-9]+[ \t]*[:=]?[ \t]*$/)) {
                    idx = substr(pre, RSTART, RLENGTH)
                    gsub(/[^0-9]/, "", idx)
                    printf "sha256:%s=%s\n", idx, tolower(val)
                }
            }
        }
    ' | sort
}
