"""One-off converter used to make src/mldsa.inc from lwip-ce mldsa.s (verify subset). Kept for reference."""
import re, sys
src = open(sys.argv[1]).read().split('\n')
# drop sign/keygen-only kernels: from label to the next kernel label
drop = {'_tls_mldsa_invntt_plain', '_tls_mldsa_power2round', '_tls_mldsa_rej_eta',
        '_tls_mldsa_chknorm', '_tls_mldsa_center', '_tls_mldsa_poly_addq'}
out, skipping = [], False
for i, line in enumerate(src):
    m = re.match(r'^([A-Za-z_][\w]*):', line)
    if m:
        skipping = m.group(1) in drop
    if line.startswith('; void tls_mldsa_') or line.startswith('; int tls_mldsa_') or line.startswith('; unsigned tls_mldsa_'):
        name = '_' + re.search(r'tls_mldsa_\w+', line).group(0)
        skipping = name in drop
    if line.startswith('\t.section') and skipping:
        skipping = False
    if skipping:
        continue
    s = line
    if re.match(r'\s*\.(assume|section|global|type)\b', s) or re.match(r'\s*extern\b', s):
        continue
    s = re.sub(r'^\s*\.equ\s+(\w+),\s*(.*)$', r'\1 := \2', s)
    s = re.sub(r'\.d24\b', 'dl', s)
    s = re.sub(r'\.space\s+(\d+)', r'rb \1', s)
    s = re.sub(r'\b0x([0-9A-Fa-f]+)', r'$\1', s)
    s = s.replace('_tls_mldsa_', 'md_').replace('_mldsa_zetas_mont', 'md_zetas')
    s = re.sub(r'\.L(\w+)', r'.\1', s)
    # operand spacing
    m = re.match(r'^(\w+:)?\t(\w+(?:\.\w+)?)\t(.*?)(\s*;.*)?$', s)
    if m:
        lab, op, args, com = m.group(1) or '', m.group(2), m.group(3), m.group(4) or ''
        args = re.sub(r'\s*,\s*', ',', args)
        args = re.sub(r'\(\s*(i[xy])\s*([+-])\s*', r'(\1\2', args)
        args = re.sub(r'\b(i[xy]) ([+-]) ', r'\1\2', args)
        s = (lab + '\n' if lab else '') + '    ' + op + ' ' + args + ('  ' + com.strip() if com else '')
    else:
        m = re.match(r'^(\w+:)?\t(\w+)\s*(;.*)?$', s)
        if m:
            lab = m.group(1) or ''
            s = (lab + '\n' if lab else '') + '    ' + m.group(2) + ('  ' + m.group(3) if m.group(3) else '')
    s = s.replace('\t', ' ')
    out.append(s.rstrip())
print('\n'.join(out))
