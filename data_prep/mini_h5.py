"""Minimal read-only HDF5 / netCDF-4 reader (superblock v2/v3, object header v1/v2,
compact links, contiguous/compact/chunked (B-tree v1) layouts, deflate + shuffle).
Enough to read cfgrib-written GloFAS/EFAS netCDF-4 files without h5py/netCDF4."""
import struct, zlib
import numpy as np


class H5:
    def __init__(self, path):
        self.b = open(path, "rb").read()
        assert self.b[:8] == b"\x89HDF\r\n\x1a\n"
        v = self.b[8]
        if v in (2, 3):
            self.root = struct.unpack_from("<Q", self.b, 36)[0]
        else:  # v0: root symbol table entry at 56+? (not needed for these files)
            raise NotImplementedError("superblock v%d" % v)
        self.vars = {}
        self._walk_group(self.root)

    # ---------------- object headers ----------------
    def _messages(self, addr):
        b = self.b
        msgs = []
        if b[addr:addr + 4] == b"OHDR":
            flags = b[addr + 5]
            p = addr + 6
            if flags & 0x20:
                p += 16
            if flags & 0x10:
                p += 4
            n = 1 << (flags & 3)
            size = int.from_bytes(b[p:p + n], "little"); p += n
            blocks = [(p, p + size, flags)]
            while blocks:
                s, e, fl = blocks.pop(0)
                q = s
                while q + 4 <= e - 4 + 4 and q < e:
                    if e - q < 4:
                        break
                    t = b[q]; sz = struct.unpack_from("<H", b, q + 1)[0]; mf = b[q + 3]
                    q += 4
                    if fl & 0x04:
                        q += 2
                    data = b[q:q + sz]
                    q += sz
                    if t == 0x10:
                        off, ln = struct.unpack_from("<QQ", data, 0)
                        blocks.append((off + 4, off + ln - 4, fl))  # OCHK sig + checksum
                    else:
                        msgs.append((t, data))
                    if e - q < 4:
                        break
        else:  # version 1 object header
            nmsg = struct.unpack_from("<H", b, addr + 2)[0]
            size = struct.unpack_from("<I", b, addr + 8)[0]
            blocks = [(addr + 16, addr + 16 + size)]
            while blocks:
                s, e = blocks.pop(0)
                q = s
                while q + 8 <= e:
                    t, sz = struct.unpack_from("<HH", b, q)
                    data = b[q + 8:q + 8 + sz]
                    q += 8 + sz
                    if t == 0x10:
                        off, ln = struct.unpack_from("<QQ", data, 0)
                        blocks.append((off, off + ln))
                    else:
                        msgs.append((t, data))
        return msgs

    def _walk_group(self, addr):
        for t, d in self._messages(addr):
            if t == 0x06:  # link
                fl = d[1]; p = 2
                ltype = 0
                if fl & 0x08:
                    ltype = d[p]; p += 1
                if fl & 0x04:
                    p += 8
                if fl & 0x10:
                    p += 1
                n = 1 << (fl & 3)
                ln = int.from_bytes(d[p:p + n], "little"); p += n
                name = d[p:p + ln].decode(); p += ln
                if ltype == 0:
                    child = struct.unpack_from("<Q", d, p)[0]
                    self.vars[name] = child
            elif t == 0x02:
                pass  # link info (dense storage would need fractal heap; not used here)

    # ---------------- dataset decoding ----------------
    def info(self, name):
        msgs = self._messages(self.vars[name])
        shape, dtype, layout, filters, attrs = None, None, None, [], {}
        for t, d in msgs:
            if t == 0x01:
                ver, nd = d[0], d[1]; fl = d[2]
                p = 4 if ver == 2 else 8
                shape = struct.unpack_from("<%dQ" % nd, d, p)
            elif t == 0x03:
                dtype = self._dtype(d)
            elif t == 0x08:
                layout = d
            elif t == 0x0B:
                filters = self._filters(d)
            elif t == 0x0C:
                try:
                    k, v = self._attr(d)
                    attrs[k] = v
                except Exception:
                    pass
        return dict(shape=shape, dtype=dtype, layout=layout, filters=filters, attrs=attrs)

    def _dtype(self, d):
        cls = d[0] & 0x0F
        bits = d[1]
        size = struct.unpack_from("<I", d, 4)[0]
        end = ">" if bits & 1 else "<"
        if cls == 0:
            signed = bits & 0x08
            return np.dtype(end + ("i" if signed else "u") + str(size))
        if cls == 1:
            return np.dtype(end + "f" + str(size))
        if cls == 3:
            return np.dtype("S%d" % size)
        return None

    def _filters(self, d):
        ver, n = d[0], d[1]
        p = 8 if ver == 1 else 2
        out = []
        for _ in range(n):
            fid = struct.unpack_from("<H", d, p)[0]; p += 2
            nlen = 0
            if ver == 1 or fid >= 256:
                nlen = struct.unpack_from("<H", d, p)[0]; p += 2
            p += 2  # flags
            nv = struct.unpack_from("<H", d, p)[0]; p += 2
            if ver == 1:
                p += (nlen + 7) // 8 * 8
            else:
                p += nlen
            vals = struct.unpack_from("<%dI" % nv, d, p); p += 4 * nv
            if ver == 1 and nv % 2:
                p += 4
            out.append((fid, vals))
        return out

    def _attr(self, d):
        ver = d[0]
        nsz, dsz, ssz = struct.unpack_from("<HHH", d, 2)
        if ver == 1:
            p = 8
            name = d[p:p + nsz].split(b"\0")[0].decode(); p += (nsz + 7) // 8 * 8
            dt = d[p:p + dsz]; p += (dsz + 7) // 8 * 8
            ds = d[p:p + ssz]; p += (ssz + 7) // 8 * 8
        else:
            p = 8 if ver == 2 else 9
            name = d[p:p + nsz].split(b"\0")[0].decode(); p += nsz
            dt = d[p:p + dsz]; p += dsz
            ds = d[p:p + ssz]; p += ssz
        dtype = self._dtype(dt)
        nd = ds[1]
        dims = struct.unpack_from("<%dQ" % nd, ds, 4 if ds[0] == 2 else 8) if nd else ()
        n = int(np.prod(dims)) if dims else 1
        if dtype is None:
            return name, None
        val = np.frombuffer(d, dtype, count=n, offset=p)
        if dtype.kind == "S":
            return name, val[0].split(b"\0")[0].decode(errors="replace")
        return name, val if n > 1 else val[0]

    def read(self, name):
        inf = self.info(name)
        shape, dtype, L = inf["shape"], inf["dtype"], inf["layout"]
        ver, cls = L[0], L[1]
        if cls == 0:
            sz = struct.unpack_from("<H", L, 2)[0]
            return np.frombuffer(L, dtype, offset=4, count=int(np.prod(shape))).reshape(shape)
        if cls == 1:
            addr, sz = struct.unpack_from("<QQ", L, 2)
            if addr == 0xFFFFFFFFFFFFFFFF:
                return np.full(shape, np.nan)
            return np.frombuffer(self.b, dtype, offset=addr, count=int(np.prod(shape))).reshape(shape)
        assert cls == 2 and ver == 3, "layout v%d class %d not supported" % (ver, cls)
        nd = L[2]
        addr = struct.unpack_from("<Q", L, 3)[0]
        cdims = struct.unpack_from("<%dI" % nd, L, 11)[:-1]
        fill = np.nan if dtype.kind == "f" else 0
        out = np.full(shape, fill, dtype=np.float64 if dtype.kind == "f" else dtype)
        for off, size, mask, coff in self._chunks(addr, len(shape)):
            raw = self.b[off:off + size]
            for fid, vals in reversed(inf["filters"]):
                if mask & (1 << inf["filters"].index((fid, vals))):
                    continue
                if fid == 1:
                    raw = zlib.decompress(raw)
                elif fid == 2:
                    es = dtype.itemsize
                    a = np.frombuffer(raw, np.uint8).reshape(es, -1)
                    raw = a.T.tobytes()
                elif fid == 3:
                    raw = raw[:-4]
                else:
                    raise NotImplementedError("filter %d" % fid)
            arr = np.frombuffer(raw, dtype, count=int(np.prod(cdims))).reshape(cdims)
            sl_out, sl_in = [], []
            for c0, cd, s in zip(coff, cdims, shape):
                e = min(c0 + cd, s)
                sl_out.append(slice(c0, e)); sl_in.append(slice(0, e - c0))
            out[tuple(sl_out)] = arr[tuple(sl_in)]
        return out

    def _chunks(self, addr, nd):
        b = self.b
        if addr == 0xFFFFFFFFFFFFFFFF:
            return
        assert b[addr:addr + 4] == b"TREE"
        level = b[addr + 5]
        n = struct.unpack_from("<H", b, addr + 6)[0]
        p = addr + 24
        ksz = 8 + 8 * (nd + 1)
        for i in range(n):
            size, mask = struct.unpack_from("<II", b, p)
            coff = struct.unpack_from("<%dQ" % nd, b, p + 8)
            child = struct.unpack_from("<Q", b, p + ksz)[0]
            p += ksz + 8
            if level == 0:
                yield child, size, mask, coff
            else:
                yield from self._chunks(child, nd)
