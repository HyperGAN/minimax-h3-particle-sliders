"""Tensor-only requests across a private local socketpair shared by two Python runtimes."""

from io import BytesIO
from struct import Struct

import torch


class Channel:
    def __init__(self, socket):
        self.file = socket.makefile("rwb")
        self.header = Struct("!Q")

    def send(self, value):
        packet = BytesIO()
        torch.save(value, packet)
        data = packet.getbuffer()
        self.file.write(self.header.pack(len(data)))
        self.file.write(data)
        self.file.flush()

    def receive(self):
        header = self.file.read(self.header.size)
        if len(header) != self.header.size:
            raise EOFError(
                "The native H3 or ParticleGAN worker closed its local connection"
            )
        (size,) = self.header.unpack(header)
        payload = self.file.read(size)
        if len(payload) != size:
            raise EOFError("Incomplete H3 tensor message")
        packet = torch.load(BytesIO(payload), weights_only=True, map_location="cpu")
        if "error" in packet:
            raise RuntimeError(packet["error"])
        return packet

    def call(self, operation, **values):
        self.send(dict(operation=operation, **values))
        return self.receive()

    def close(self):
        self.file.close()
