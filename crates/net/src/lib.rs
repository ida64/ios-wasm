//! The router at the other end of the emulated network cable.
//!
//! A web page cannot open network connections of its own, so scripts/proxy.mjs makes them for it. This
//! router ends the guest's TCP connections here and passes only their contents on, as messages; UDP
//! datagrams are passed on one by one. It also gives the guest its address. There is no thread, clock or
//! socket in here: the owner moves frames and messages in and out and calls `poll`.
//!
//! # Messages
//! Integers are little endian; `id` is a u32 that names a connection.
//! | first byte | to the proxy | from the proxy |
//! |---|---|---|
//! | 1 | open: id, IPv4 address, port u16 | |
//! | 2 | data: id, bytes | the same |
//! | 3 | no more data: id | the same |
//! | 4 | abort: id | failed or aborted: id |
//! | 5 | taken: id, number of data bytes u32 | the same |
//! | 6 | datagram: guest's port u16, IPv4 address, port u16, bytes | the same, address and port being the sender's |
//!
//! Each side has at most `WINDOW` data bytes per connection under way that the other has not taken.
//! The router's own address stands for the proxy's name server.
use smoltcp::iface::{Config, Interface, SocketHandle, SocketSet};
use smoltcp::phy::{ChecksumCapabilities, Device, DeviceCapabilities, Medium, RxToken, TxToken};
use smoltcp::socket::tcp::{Socket, SocketBuffer, State};
use smoltcp::time::{Duration, Instant};
use smoltcp::wire::{
    ArpPacket, DhcpMessageType, DhcpOption, DhcpPacket, DhcpRepr, EthernetAddress, EthernetFrame, EthernetProtocol, IpAddress, IpCidr,
    IpListenEndpoint, IpProtocol, Ipv4Address, Ipv4Packet, Ipv4Repr, TcpPacket, UdpPacket, UdpRepr,
};
use std::collections::{BTreeMap, VecDeque};

pub const ROUTER: Ipv4Address = Ipv4Address::new(10, 0, 2, 2);
pub const GUEST: Ipv4Address = Ipv4Address::new(10, 0, 2, 15);
const NETMASK: Ipv4Address = Ipv4Address::new(255, 255, 255, 0);
const ROUTER_MAC: EthernetAddress = EthernetAddress([0x02, 0x4e, 0x42, 0, 0, 5]);
const LEASE: u32 = 24 * 3600;
const MTU: usize = 1500;
/// See the module's description.
pub const WINDOW: usize = 256 << 10;
const MAX_CONNECTIONS: usize = 256;
const MESSAGE_BYTES: usize = 32 << 10;

const OPEN: u8 = 1;
const DATA: u8 = 2;
const END: u8 = 3;
const ABORT: u8 = 4;
const TAKEN: u8 = 5;
const DATAGRAM: u8 = 6;

/// Frames on their way through the TCP/IP stack.
#[derive(Default)]
struct Wire { input: VecDeque<Box<[u8]>>, output: VecDeque<Vec<u8>> }
struct Input(Box<[u8]>);
struct Output<'a>(&'a mut VecDeque<Vec<u8>>);
impl RxToken for Input {
    fn consume<R, F: FnOnce(&[u8]) -> R>(self, f: F) -> R { f(&self.0) }
}
impl TxToken for Output<'_> {
    fn consume<R, F: FnOnce(&mut [u8]) -> R>(self, len: usize, f: F) -> R {
        let mut frame = vec![0; len];
        let result = f(&mut frame);
        self.0.push_back(frame);
        result
    }
}
impl Device for Wire {
    type RxToken<'a> = Input;
    type TxToken<'a> = Output<'a>;
    fn receive(&mut self, _: Instant) -> Option<(Input, Output<'_>)> { Some((Input(self.input.pop_front()?), Output(&mut self.output))) }
    fn transmit(&mut self, _: Instant) -> Option<Output<'_>> { Some(Output(&mut self.output)) }
    fn capabilities(&self) -> DeviceCapabilities {
        let mut c = DeviceCapabilities::default();
        c.medium = Medium::Ethernet;
        c.max_transmission_unit = MTU + 14;
        // Keeps one connection from filling the cable's queue in one go.
        c.max_burst_size = Some(64);
        c
    }
}

type Peer = (Ipv4Address, u16);
struct Connection {
    socket: SocketHandle,
    guest_port: u16,
    peer: Peer,
    /// Bytes sent to the proxy that it has not taken yet.
    under_way: usize,
    /// Bytes from the proxy that do not fit into the socket yet.
    waiting: VecDeque<u8>,
    /// Neither side sends more data.
    guest_ended: bool,
    peer_ended: bool,
    /// The proxy no longer knows the connection.
    forgotten: bool,
}

pub struct Router {
    wire: Wire,
    interface: Interface,
    sockets: SocketSet<'static>,
    connections: BTreeMap<u32, Connection>,
    next_id: u32,
    guest: Option<EthernetAddress>,
    online: bool,
    messages: VecDeque<Vec<u8>>,
}

fn message(kind: u8, id: u32, rest: &[u8]) -> Vec<u8> { [&[kind][..], &id.to_le_bytes(), rest].concat() }
fn instant(now_ms: f64) -> Instant { Instant::from_micros((now_ms * 1000.0) as i64) }

impl Router {
    /// `seed` makes TCP sequence numbers unpredictable. Times are in milliseconds, from any start.
    pub fn new(seed: u64, now_ms: f64) -> Self {
        let mut wire = Wire::default();
        let mut config = Config::new(ROUTER_MAC.into());
        config.random_seed = seed;
        let mut interface = Interface::new(config, &mut wire, instant(now_ms));
        interface.update_ip_addrs(|a| { let _ = a.push(IpCidr::new(ROUTER.into(), 24)); });
        // Every address outside is reached through, and answered by, the router itself.
        let _ = interface.routes_mut().add_default_ipv4_route(ROUTER);
        interface.set_any_ip(true);
        Self {
            wire, interface, sockets: SocketSet::new(Vec::new()), connections: BTreeMap::new(), next_id: 1, guest: None,
            online: false, messages: VecDeque::new(),
        }
    }
    /// Without a proxy, connections are refused and the existing ones end.
    pub fn set_online(&mut self, online: bool) {
        self.online = online;
        self.messages.clear();
        if online { return }
        for c in self.connections.values_mut() {
            c.forgotten = true;
            self.sockets.get_mut::<Socket>(c.socket).abort();
        }
    }
    /// The next message for the proxy.
    pub fn next_message(&mut self) -> Option<Vec<u8>> { self.messages.pop_front() }
    /// The next frame for the guest.
    pub fn next_frame(&mut self) -> Option<Vec<u8>> { self.wire.output.pop_front() }

    /// Takes a frame from the guest.
    pub fn frame(&mut self, frame: Box<[u8]>) {
        if self.inspect(&frame).is_none() { self.wire.input.push_back(frame) }
    }
    /// Handles what the TCP/IP stack does not. `None`: the frame is for the stack.
    fn inspect(&mut self, frame: &[u8]) -> Option<()> {
        let ethernet = EthernetFrame::new_checked(frame).ok()?;
        if ethernet.ethertype() == EthernetProtocol::Arp {
            // The stack takes every address for its own. If it answered for the guest's, the guest would
            // give that address up as one that is already used.
            let arp = ArpPacket::new_checked(ethernet.payload()).ok()?;
            return (arp.target_protocol_addr() != ROUTER.octets()).then_some(());
        }
        if ethernet.ethertype() != EthernetProtocol::Ipv4 { return None }
        self.guest = Some(ethernet.src_addr());
        let ip = Ipv4Packet::new_checked(ethernet.payload()).ok()?;
        match ip.next_header() {
            IpProtocol::Tcp => {
                let tcp = TcpPacket::new_checked(ip.payload()).ok()?;
                if tcp.syn() && !tcp.ack() && ip.src_addr() == GUEST { self.connect(tcp.src_port(), (ip.dst_addr(), tcp.dst_port())) }
                None
            }
            IpProtocol::Udp => {
                let udp = UdpPacket::new_checked(ip.payload()).ok()?;
                if udp.dst_port() == 67 { self.dhcp(ethernet.src_addr(), udp.payload()) }
                else if self.online && ip.src_addr() == GUEST && is_host(ip.dst_addr()) {
                    let mut m = vec![DATAGRAM];
                    m.extend(udp.src_port().to_le_bytes());
                    m.extend(ip.dst_addr().octets());
                    m.extend(udp.dst_port().to_le_bytes());
                    m.extend(udp.payload());
                    self.messages.push_back(m);
                }
                Some(())
            }
            _ => None,
        }
    }
    fn connect(&mut self, guest_port: u16, peer: Peer) {
        if !self.online || peer.1 == 0 || !is_host(peer.0) { return }
        // A repeated SYN belongs to the connection there is, unless that one is over.
        let old = self.connections.iter().find(|(_, c)| c.guest_port == guest_port && c.peer == peer).map(|(id, c)| (*id, c.socket));
        if let Some((id, socket)) = old {
            if !matches!(self.sockets.get::<Socket>(socket).state(), State::Closed | State::TimeWait) { return }
            self.remove(id);
        }
        if self.connections.len() == MAX_CONNECTIONS { return }
        let mut socket = Socket::new(SocketBuffer::new(vec![0; 64 << 10]), SocketBuffer::new(vec![0; 128 << 10]));
        socket.set_nagle_enabled(false);
        // A guest that vanished must not keep the proxy's connection open for ever.
        socket.set_keep_alive(Some(Duration::from_secs(60)));
        socket.set_timeout(Some(Duration::from_secs(180)));
        let local = IpListenEndpoint { addr: Some(IpAddress::Ipv4(peer.0)), port: peer.1 };
        if socket.listen(local).is_err() { return }
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1);
        self.connections.insert(id, Connection {
            socket: self.sockets.add(socket), guest_port, peer, under_way: 0, waiting: VecDeque::new(),
            guest_ended: false, peer_ended: false, forgotten: false,
        });
        let [a, b] = peer.1.to_le_bytes();
        self.messages.push_back(message(OPEN, id, &[&peer.0.octets()[..], &[a, b]].concat()));
    }
    fn remove(&mut self, id: u32) {
        let Some(c) = self.connections.remove(&id) else { return };
        self.sockets.remove(c.socket);
        if !c.forgotten { self.messages.push_back(message(ABORT, id, &[])) }
    }

    /// Takes a message from the proxy. Damaged ones are ignored.
    pub fn message(&mut self, message: &[u8]) {
        let Some((&kind, rest)) = message.split_first() else { return };
        if kind == DATAGRAM {
            let Some((&[p0, p1, a, b, c, d, q0, q1], data)) = rest.split_first_chunk() else { return };
            self.datagram((Ipv4Address::new(a, b, c, d), u16::from_le_bytes([q0, q1])), GUEST, u16::from_le_bytes([p0, p1]), data);
            return;
        }
        let Some((id, rest)) = rest.split_first_chunk() else { return };
        let Some(c) = self.connections.get_mut(&u32::from_le_bytes(*id)) else { return };
        match kind {
            DATA if !c.peer_ended && c.waiting.len() + rest.len() <= WINDOW => c.waiting.extend(rest),
            END => c.peer_ended = true,
            TAKEN => if let Some(n) = rest.first_chunk() { c.under_way = c.under_way.saturating_sub(u32::from_le_bytes(*n) as usize) },
            // Also for a proxy that breaks the rules.
            _ => {
                c.forgotten = kind == ABORT;
                self.sockets.get_mut::<Socket>(c.socket).abort();
            }
        }
    }

    /// Does all work there is. Returns after how many milliseconds to call it again at the latest.
    pub fn poll(&mut self, now_ms: f64) -> Option<f64> {
        let now = instant(now_ms);
        self.interface.poll(now, &mut self.wire, &mut self.sockets);
        let mut buffer = vec![0; MESSAGE_BYTES];
        let mut over = Vec::new();
        for (&id, c) in &mut self.connections {
            let socket = self.sockets.get_mut::<Socket>(c.socket);
            while c.under_way < WINDOW && socket.can_recv() {
                let most = buffer.len().min(WINDOW - c.under_way);
                let n = socket.recv_slice(&mut buffer[..most]).unwrap_or(0);
                if n == 0 { break }
                c.under_way += n;
                self.messages.push_back(message(DATA, id, &buffer[..n]));
            }
            let mut taken = 0;
            while !c.waiting.is_empty() && socket.can_send() {
                let n = socket.send_slice(c.waiting.as_slices().0).unwrap_or(0);
                if n == 0 { break }
                c.waiting.drain(..n);
                taken += n;
            }
            if taken > 0 { self.messages.push_back(message(TAKEN, id, &(taken as u32).to_le_bytes())) }
            let state = socket.state();
            if matches!(state, State::CloseWait | State::Closing | State::LastAck | State::TimeWait) && !c.guest_ended && !socket.can_recv() {
                c.guest_ended = true;
                self.messages.push_back(message(END, id, &[]));
            }
            if c.peer_ended && c.waiting.is_empty() && matches!(state, State::Established | State::CloseWait) { socket.close() }
            match state {
                // Both sides ended in order, so the proxy has forgotten it too.
                State::TimeWait | State::Closed if c.guest_ended && c.peer_ended => c.forgotten = true,
                _ => {}
            }
            // The SYN that made a listening socket was not valid.
            if matches!(state, State::Closed | State::Listen) { over.push(id) }
        }
        // Sends resets, and what was written above.
        self.interface.poll(now, &mut self.wire, &mut self.sockets);
        for id in over { self.remove(id) }
        self.interface.poll_delay(now, &self.sockets).map(|d| d.total_micros() as f64 / 1000.0)
    }

    /// Sends a UDP datagram to the guest.
    fn datagram(&mut self, from: Peer, to: Ipv4Address, port: u16, data: &[u8]) {
        let Some(mac) = self.guest else { return };
        let udp = UdpRepr { src_port: from.1, dst_port: port };
        let ip = Ipv4Repr { src_addr: from.0, dst_addr: to, next_header: IpProtocol::Udp, payload_len: udp.header_len() + data.len(), hop_limit: 64 };
        // Larger ones would need fragments.
        if ip.buffer_len() + ip.payload_len > MTU { return }
        let mut frame = EthernetFrame::new_unchecked(vec![0; EthernetFrame::<&[u8]>::buffer_len(ip.buffer_len() + ip.payload_len)]);
        frame.set_src_addr(ROUTER_MAC);
        frame.set_dst_addr(mac);
        frame.set_ethertype(EthernetProtocol::Ipv4);
        let sums = ChecksumCapabilities::default();
        let mut packet = Ipv4Packet::new_unchecked(frame.payload_mut());
        ip.emit(&mut packet, &sums);
        let mut segment = UdpPacket::new_unchecked(packet.payload_mut());
        udp.emit(&mut segment, &from.0.into(), &to.into(), data.len(), |out| out.copy_from_slice(data), &sums);
        self.wire.output.push_back(frame.into_inner());
    }
    fn dhcp(&mut self, mac: EthernetAddress, request: &[u8]) {
        let Some(request) = DhcpPacket::new_checked(request).ok() else { return };
        let Ok(ask) = DhcpRepr::parse(&request) else { return };
        let other_server = ask.server_identifier.is_some_and(|s| s != ROUTER);
        let wanted = ask.requested_ip.unwrap_or(ask.client_ip);
        let answer = match ask.message_type {
            DhcpMessageType::Discover => DhcpMessageType::Offer,
            DhcpMessageType::Request if other_server => return,
            DhcpMessageType::Request if wanted == GUEST => DhcpMessageType::Ack,
            DhcpMessageType::Request => DhcpMessageType::Nak,
            _ => return,
        };
        let granted = answer != DhcpMessageType::Nak;
        let reply = DhcpRepr {
            message_type: answer, transaction_id: ask.transaction_id, secs: 0, client_hardware_address: mac,
            client_ip: Ipv4Address::UNSPECIFIED, your_ip: if granted { GUEST } else { Ipv4Address::UNSPECIFIED }, server_ip: ROUTER,
            router: granted.then_some(ROUTER), subnet_mask: granted.then_some(NETMASK), relay_agent_ip: Ipv4Address::UNSPECIFIED,
            broadcast: false, requested_ip: None, client_identifier: None, server_identifier: Some(ROUTER), parameter_request_list: None,
            dns_servers: None, max_size: None, lease_duration: granted.then_some(LEASE), renew_duration: None, rebind_duration: None,
            additional_options: if granted { &[DhcpOption { kind: 6, data: &[10, 0, 2, 2] }] } else { &[] },
        };
        let mut data = vec![0; reply.buffer_len()];
        if reply.emit(&mut DhcpPacket::new_unchecked(&mut data)).is_err() { return }
        self.guest = Some(mac);
        // The guest has no address yet, or may have the wrong one.
        self.datagram((ROUTER, 67), Ipv4Address::BROADCAST, 68, &data);
    }
}

/// One machine, reachable through the router. The router itself counts, as the name server.
fn is_host(a: Ipv4Address) -> bool {
    !(a.is_multicast() || a.is_broadcast() || a.is_unspecified() || a.is_loopback() || a == GUEST || a == Ipv4Address::new(10, 0, 2, 255))
}

#[cfg(test)]
mod tests {
    use super::*;
    use smoltcp::wire::IpEndpoint;

    const SITE: Ipv4Address = Ipv4Address::new(93, 184, 216, 34);
    const MAC: EthernetAddress = EthernetAddress([2, 0, 0, 0, 0, 1]);

    /// A guest with a TCP/IP stack of its own at the other end of the cable.
    struct Rig { router: Router, wire: Wire, interface: Interface, sockets: SocketSet<'static>, now: f64, sent: Vec<Vec<u8>> }
    impl Rig {
        fn new() -> Self {
            let mut wire = Wire::default();
            let mut interface = Interface::new(Config::new(MAC.into()), &mut wire, instant(0.0));
            interface.update_ip_addrs(|a| a.push(IpCidr::new(GUEST.into(), 24)).unwrap());
            interface.routes_mut().add_default_ipv4_route(ROUTER).unwrap();
            let mut router = Router::new(7, 0.0);
            router.set_online(true);
            Self { router, wire, interface, sockets: SocketSet::new(Vec::new()), now: 0.0, sent: Vec::new() }
        }
        fn run(&mut self, rounds: usize) {
            for _ in 0..rounds {
                self.now += 1.0;
                self.interface.poll(instant(self.now), &mut self.wire, &mut self.sockets);
                for f in std::mem::take(&mut self.wire.output) { self.router.frame(f.into()) }
                self.router.poll(self.now);
                while let Some(f) = self.router.next_frame() { self.wire.input.push_back(f.into()) }
                while let Some(m) = self.router.next_message() { self.sent.push(m) }
            }
        }
        fn open(&mut self, port: u16) -> SocketHandle {
            let mut s = Socket::new(SocketBuffer::new(vec![0; 65535]), SocketBuffer::new(vec![0; 65535]));
            s.connect(self.interface.context(), IpEndpoint::new(SITE.into(), 443), port).unwrap();
            self.sockets.add(s)
        }
        fn socket(&mut self, h: SocketHandle) -> &mut Socket<'static> { self.sockets.get_mut(h) }
        /// Data bytes the proxy got for `id`.
        fn data(&self, id: u32) -> Vec<u8> {
            self.sent.iter().filter(|m| m[0] == DATA && m[1..5] == id.to_le_bytes()).flat_map(|m| m[5..].to_vec()).collect()
        }
        fn count(&self, kind: u8) -> usize { self.sent.iter().filter(|m| m[0] == kind).count() }
    }

    #[test]
    fn a_connection_carries_data_both_ways_and_ends_in_order() {
        let mut r = Rig::new();
        let h = r.open(50000);
        r.run(10);
        assert_eq!(r.sent, [message(OPEN, 1, &[93, 184, 216, 34, 0xbb, 1])]);
        assert_eq!(r.socket(h).state(), State::Established);
        r.socket(h).send_slice(b"hello").unwrap();
        r.run(5);
        assert_eq!(r.data(1), b"hello");
        r.router.message(&message(TAKEN, 1, &5u32.to_le_bytes()));
        r.router.message(&message(DATA, 1, b"answer"));
        r.router.message(&message(END, 1, &[]));
        r.run(10);
        let mut got = [0; 20];
        assert_eq!(r.socket(h).recv_slice(&mut got), Ok(6));
        assert_eq!(r.sent.last().unwrap(), &message(TAKEN, 1, &6u32.to_le_bytes()));
        assert!(!r.socket(h).may_recv());
        r.socket(h).close();
        r.run(20);
        assert_eq!((r.count(END), r.count(ABORT)), (1, 0));
        // TIME-WAIT passes, and nothing is left.
        r.now += 60_000.0;
        r.run(5);
        assert!(r.router.connections.is_empty());
        assert_eq!(r.count(ABORT), 0);
    }

    #[test]
    fn neither_side_gets_more_than_the_window_ahead() {
        let mut r = Rig::new();
        let h = r.open(50000);
        r.run(10);
        let block = vec![1; 60_000];
        for _ in 0..40 { let _ = r.socket(h).send_slice(&block); r.run(10) }
        assert_eq!(r.data(1).len(), WINDOW);
        r.router.message(&message(TAKEN, 1, &(WINDOW as u32).to_le_bytes()));
        r.run(20);
        assert!(r.data(1).len() > WINDOW);
        // A megabyte arrives whole and in order, although the proxy has to wait for the guest.
        let all: Vec<u8> = (0..1_000_000u32).map(|i| (i % 251) as u8).collect();
        let (mut at, mut got, mut buffer) = (0, Vec::new(), vec![0; 65535]);
        for _ in 0..5000 {
            let taken: usize = r.sent.iter().filter(|m| m[0] == TAKEN).map(|m| u32::from_le_bytes(m[5..9].try_into().unwrap()) as usize).sum();
            while at < all.len() && at - taken + 16384 <= WINDOW {
                let end = all.len().min(at + 16384);
                r.router.message(&message(DATA, 1, &all[at..end]));
                at = end;
            }
            r.run(1);
            while let Ok(n @ 1..) = r.socket(h).recv_slice(&mut buffer) { got.extend_from_slice(&buffer[..n]) }
            if got.len() == all.len() { break }
        }
        assert!(got == all, "{} of {} bytes", got.len(), all.len());
    }

    #[test]
    fn failures_reach_the_guest_and_leave_nothing_behind() {
        let mut r = Rig::new();
        let h = r.open(50000);
        r.run(10);
        r.router.message(&message(ABORT, 1, &[]));
        r.run(10);
        assert_eq!(r.socket(h).state(), State::Closed);
        assert!(r.router.connections.is_empty());
        assert_eq!(r.count(ABORT), 0, "the proxy already knows");
        // The guest gives up: the proxy is told.
        let h = r.open(50001);
        r.run(10);
        r.socket(h).abort();
        r.run(10);
        assert_eq!((r.count(ABORT), r.router.connections.len()), (1, 0));
        // The proxy is gone: open connections end and new ones are refused.
        let (h, late) = (r.open(50002), r.open(50003));
        r.run(10);
        r.router.set_online(false);
        r.run(10);
        assert_eq!((r.socket(h).state(), r.socket(late).state()), (State::Closed, State::Closed));
        let h = r.open(50004);
        r.run(10);
        assert_eq!((r.socket(h).state(), r.router.connections.len()), (State::Closed, 0));
        r.router.message(&[]);
        r.router.message(&[DATAGRAM, 1]);
        r.router.message(&message(9, 77, &[]));
    }

    fn udp(from: (Ipv4Address, u16), to: (Ipv4Address, u16), data: &[u8]) -> Box<[u8]> {
        let mut r = Router::new(0, 0.0);
        r.guest = Some(ROUTER_MAC);
        r.datagram(from, to.0, to.1, data);
        let mut frame = r.next_frame().unwrap();
        frame[6..12].copy_from_slice(&MAC.0);
        frame.into()
    }
    #[test]
    fn datagrams_pass_in_both_directions() {
        let mut r = Rig::new();
        r.router.frame(udp((GUEST, 5353), (ROUTER, 53), b"query"));
        let want = [&[DATAGRAM, 0xe9, 0x14, 10, 0, 2, 2, 53, 0][..], b"query"].concat();
        assert_eq!(r.router.next_message(), Some(want));
        r.router.message(&[&[DATAGRAM, 0xe9, 0x14, 10, 0, 2, 2, 53, 0][..], b"reply"].concat());
        assert_eq!(r.router.next_frame().unwrap()[42..], *b"reply");
        // Local chatter stays local.
        r.router.frame(udp((GUEST, 5353), (Ipv4Address::new(224, 0, 0, 251), 5353), b"mdns"));
        assert_eq!(r.router.next_message(), None);
    }

    #[test]
    fn the_router_answers_for_its_own_address_only() {
        use smoltcp::wire::{ArpOperation, ArpRepr};
        // What the guest sends: a probe, an announcement of its address, and a question for the router.
        for (sender, target, answered) in [(Ipv4Address::UNSPECIFIED, GUEST, false), (GUEST, GUEST, false), (GUEST, ROUTER, true)] {
            let mut router = Router::new(0, 0.0);
            let arp = ArpRepr::EthernetIpv4 {
                operation: ArpOperation::Request, source_hardware_addr: MAC, source_protocol_addr: sender,
                target_hardware_addr: EthernetAddress([0; 6]), target_protocol_addr: target,
            };
            let mut frame = EthernetFrame::new_unchecked(vec![0; 14 + arp.buffer_len()]);
            frame.set_src_addr(MAC);
            frame.set_dst_addr(EthernetAddress::BROADCAST);
            frame.set_ethertype(EthernetProtocol::Arp);
            arp.emit(&mut ArpPacket::new_unchecked(frame.payload_mut()));
            router.frame(frame.into_inner().into());
            router.poll(1.0);
            assert_eq!(router.next_frame().is_some(), answered, "{sender} asks for {target}");
        }
    }

    #[test]
    fn the_guest_gets_its_address_and_name_server() {
        let mut router = Router::new(0, 0.0);
        let mut ask = |kind, requested_ip| {
            let request = DhcpRepr {
                message_type: kind, transaction_id: 99, secs: 0, client_hardware_address: MAC, client_ip: Ipv4Address::UNSPECIFIED,
                your_ip: Ipv4Address::UNSPECIFIED, server_ip: Ipv4Address::UNSPECIFIED, router: None, subnet_mask: None,
                relay_agent_ip: Ipv4Address::UNSPECIFIED, broadcast: false, requested_ip, client_identifier: None, server_identifier: None,
                parameter_request_list: None, dns_servers: None, max_size: None, lease_duration: None, renew_duration: None,
                rebind_duration: None, additional_options: &[],
            };
            let mut data = vec![0; request.buffer_len()];
            request.emit(&mut DhcpPacket::new_unchecked(&mut data)).unwrap();
            router.frame(udp((Ipv4Address::UNSPECIFIED, 68), (Ipv4Address::BROADCAST, 67), &data));
            let frame = router.next_frame().unwrap();
            let packet = DhcpPacket::new_checked(&frame[42..]).unwrap();
            let reply = DhcpRepr::parse(&packet).unwrap();
            assert_eq!(reply.transaction_id, 99);
            (reply.message_type, reply.your_ip, reply.router, reply.dns_servers.map(|d| d.to_vec()))
        };
        let granted = |kind| (kind, GUEST, Some(ROUTER), Some(vec![ROUTER]));
        assert_eq!(ask(DhcpMessageType::Discover, None), granted(DhcpMessageType::Offer));
        assert_eq!(ask(DhcpMessageType::Request, Some(GUEST)), granted(DhcpMessageType::Ack));
        assert_eq!(ask(DhcpMessageType::Request, Some(SITE)).0, DhcpMessageType::Nak);
    }
}
