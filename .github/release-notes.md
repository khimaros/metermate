## install

### linux (reap)

```sh
reap install github.com/khimaros/metermate
```

### manual

download the archive for your architecture from the assets below, verify checksums, and extract:

```sh
sha256sum -c SHA256SUMS --ignore-missing
tar -xzf metermate-<version>-<target>.tar.gz
```

## quick start

```sh
metermate --version
cp metermate.toml metermate.local.toml
metermate --source clip.mp4 --dry-run
```
