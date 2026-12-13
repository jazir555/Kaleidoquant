import os, time, random, threading

TMP = r'C:\Users\mmeadow\AppData\Local\Temp\kilo\io_bench.bin'
SIZE = 20 << 30
CHUNK = 6_750_208  # 412 * 16384, the tier3 emit chunk write size
buf = b'\xab' * CHUNK
random.seed(1)
offsets = list(range(0, SIZE - CHUNK, CHUNK))
random.shuffle(offsets)
offsets = offsets[:3000]  # ~20 GB of writes

def bench(label, preallocate):
    fd = os.open(TMP, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o666)
    if preallocate:
        t0 = time.time()
        chunk = b'\x00' * (1 << 22)
        written = 0
        while written < SIZE:
            n = min(len(chunk), SIZE - written)
            os.write(fd, chunk[:n])
            written += n
        print(f'  preallocate zero-fill: {time.time()-t0:.1f}s', flush=True)
    else:
        os.lseek(fd, SIZE - 1, os.SEEK_SET)
        os.write(fd, b'\x00')
    t0 = time.time()
    for off in offsets:
        os.lseek(fd, off, os.SEEK_SET)
        os.write(fd, buf)
    dt = time.time() - t0
    os.close(fd)
    os.remove(TMP)
    gb = len(offsets) * CHUNK / 1e9
    print(f'{label}: {gb:.1f} GB random writes in {dt:.1f}s = {gb/dt:.2f} GB/s', flush=True)

print('sparse file:')
bench('sparse', False)
print('preallocated file:')
bench('preallocated', True)
