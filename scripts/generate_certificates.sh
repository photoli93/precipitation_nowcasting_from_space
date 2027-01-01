#!/usr/bin/env bash
# Creates a private certificate authority (CA) and a TLS certificate for the
# SuperLink, signed by that CA. SuperNodes and the flwr CLI trust the CA
# certificate (ca.crt) and can then check that they talk to the real SuperLink.
#
#   bash scripts/generate_certificates.sh [host ...]
#
# Every address a client uses to reach the SuperLink must be listed in the
# certificate (subjectAltName), or the TLS handshake fails. localhost and
# 127.0.0.1 are always included; add the Mac's LAN IP and/or its .local name,
# e.g. bash scripts/generate_certificates.sh 192.168.0.41 my-mac.local
# If the Mac's IP changes (DHCP), run the script again with the new one.
#
# Output in certificates/ (gitignored). ca.key and server.key are private keys:
# they never leave the Mac. Only ca.crt is copied to the other machines.
set -euo pipefail

OUT="${OUT:-certificates}"
DAYS=365
mkdir -p "$OUT"

san="DNS:localhost,IP:127.0.0.1"
for host in "$@"; do
  if [[ "$host" =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]]; then san+=",IP:$host"; else san+=",DNS:$host"; fi
done

# 1. The certificate authority: a key pair and a self-signed certificate.
cat > "$OUT/ca.cnf" <<CNF
[req]
distinguished_name = dn
x509_extensions = v3_ca
prompt = no
[dn]
CN = precipitation-fl-ca
[v3_ca]
basicConstraints = critical, CA:TRUE
keyUsage = critical, keyCertSign, cRLSign
subjectKeyIdentifier = hash
CNF
openssl genrsa -out "$OUT/ca.key" 4096 2>/dev/null
openssl req -x509 -new -key "$OUT/ca.key" -sha256 -days "$DAYS" -config "$OUT/ca.cnf" -out "$OUT/ca.crt"

# 2. The SuperLink: a key pair, a signing request, and the certificate signed by the CA.
cat > "$OUT/server.ext" <<EXT
basicConstraints = CA:FALSE
keyUsage = critical, digitalSignature, keyEncipherment
extendedKeyUsage = serverAuth
subjectAltName = $san
EXT
openssl genrsa -out "$OUT/server.key" 4096 2>/dev/null
openssl req -new -key "$OUT/server.key" -subj "/CN=superlink" -out "$OUT/server.csr"
openssl x509 -req -in "$OUT/server.csr" -CA "$OUT/ca.crt" -CAkey "$OUT/ca.key" -CAcreateserial \
  -days "$DAYS" -sha256 -extfile "$OUT/server.ext" -out "$OUT/server.pem" 2>/dev/null

rm -f "$OUT/server.csr" "$OUT/server.ext" "$OUT/ca.cnf" "$OUT/ca.srl"
chmod 600 "$OUT/ca.key" "$OUT/server.key"

openssl verify -CAfile "$OUT/ca.crt" "$OUT/server.pem"
echo "subjectAltName: $san"