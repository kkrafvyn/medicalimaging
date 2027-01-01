"""Bounded MLLP client for explicitly configured TLS endpoints."""
import socket, ssl
from .integration_clients import hl7_referral
START=b'\x0b'; END=b'\x1c\r'

def frame(message):
    raw=message.encode('ascii')
    if not raw or len(raw)>100000 or START in raw or b'\x1c' in raw: raise ValueError('Invalid MLLP message')
    return START+raw+END

def receive(sock,limit=100000):
    data=bytearray()
    while len(data)<=limit+3:
        chunk=sock.recv(4096)
        if not chunk: raise ValueError('Incomplete MLLP frame')
        data.extend(chunk)
        if data[:1]!=START: raise ValueError('Invalid frame start')
        if END in data:
            body,tail=bytes(data[1:]).split(END,1)
            if tail or len(body)>limit or START in body or b'\x1c' in body: raise ValueError('Invalid frame')
            return body.decode('ascii')
    raise ValueError('Frame too large')

def verify_ack(message,control):
    rows=[r.split('|') for r in message.strip('\r').split('\r')]
    msa=[r for r in rows if r[0]=='MSA']
    if not rows or rows[0][0]!='MSH' or len(msa)!=1 or len(msa[0])<3 or msa[0][2]!=control or msa[0][1]!='AA': raise ValueError('Order not acknowledged')
    return True

def send_order(host,port,message,*,timeout=10,context=None):
    control=hl7_referral(message)['message_id']
    ctx=context or ssl.create_default_context()
    if not ctx.check_hostname or ctx.verify_mode!=ssl.CERT_REQUIRED: raise ValueError('Verified TLS required')
    with socket.create_connection((host,port),timeout=timeout) as raw:
        with ctx.wrap_socket(raw,server_hostname=host) as conn:
            conn.sendall(frame(message)); return verify_ack(receive(conn),control)
