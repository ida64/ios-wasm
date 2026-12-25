/* Does at every start what this machine's missing flash storage would have done.
 *
 * System keybag: on a device the restore creates it. A disk made from the restore image has none, and
 * without it the system stops at `keybagd --init`.
 *
 * Platform UUID and the resource "IONVRAM": the kernel publishes both when the driver of the NVRAM
 * flash partition registers (registerNVRAMController, 0x8034b710), and there is no such partition.
 * Two parties wait for them without a time limit:
 * - configd's IPConfiguration, in gethostuuid. configd would never answer its other clients; Safari
 *   asks it about captive networks while launching and is killed by the launch watchdog.
 * - AppleARMBacklight, in its start (0x805aa50c). It would never be registered, and the display driver
 *   uses it without a check when the screen is switched on again (0x8131789c), which is a panic.
 * NVRAM itself works without a driver, except that changes are lost at the end.
 *
 * launchd runs this program, installed as /usr/libexec/HorizonSetup, after checking the volumes and
 * before mounting them (boot task "restore-datapartition"); keybagd and configd come later.
 *
 * It also leaves a second process behind that shuts the system down when the user presses Stop. */
extern char **environ;
int *__error(void);
int close(int);
int dprintf(int, const char *, ...);
void *dlopen(const char *, int);
void *dlsym(void *, const char *);
int open(const char *, int, ...);
int posix_spawn(int *, const char *, const void *, const void *, char *const[], char *const[]);
long read(int, void *, unsigned long);
int reboot(int);
void sync(void);
int unmount(const char *, int);
int waitpid(int, int *, int);

#define PROGRAM "/usr/libexec/HorizonSetup"
#define DATA "/private/var"
#define BAG DATA "/keybags/systembag.kb"
#define MOBILE_KEYBAG "/System/Library/PrivateFrameworks/MobileKeyBag.framework/MobileKeyBag"
#define CORE_FOUNDATION "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"
#define IOKIT "/System/Library/Frameworks/IOKit.framework/IOKit"
/* What the kernel derives from boot.rs's `ecid` and CHIP_ID: a version 5 UUID of the unique-chip-id and
 * chip-id properties in the namespace at 0x80389c04. */
#define PLATFORM_UUID "0205E9BF-F0D8-5FE6-BC9E-5E476B56725D"
enum { NO_FILE = 2 /* ENOENT */, NOW = 2 /* RTLD_NOW */, FORCE = 0x80000 /* MNT_FORCE */, HALT = 8 /* RB_HALT */ };

/* First argument: passcode, or null for none. Second: where the data volume is mounted. */
typedef int create_system_bag(const void *passcode, const char *volume);
typedef const void *make_string(const void *allocator, const char *text, unsigned encoding);
typedef void *make_matching(const char *class_name);
/* Releases `matching`. */
typedef unsigned find_service(unsigned port, const void *matching);
typedef int set_property(unsigned entry, const void *name, const void *value);

static int fail(const char *step, int error) {
    dprintf(2, "n42 firstboot: %s failed: %d\n", step, error);
    return 1;
}

/* 0 if there is a keybag, NO_FILE if there is none, -1 if the file is not a property list, else errno. */
static int check_bag(void) {
    static const char magic[] = "bplist00";
    char head[8];
    int fd = open(BAG, 0);
    if (fd < 0) return *__error();
    long n = read(fd, head, sizeof head);
    int error = n < 0 ? *__error() : 0;
    close(fd);
    if (error) return error;
    if (n != sizeof head) return -1;
    for (int i = 0; i < n; i++) if (head[i] != magic[i]) return -1;
    return 0;
}

static int mount_data(void) {
    char *args[] = { "mount", DATA, 0 };
    int pid, status, error = posix_spawn(&pid, "/sbin/mount", 0, 0, args, environ);
    if (error) return error;
    if (waitpid(pid, &status, 0) != pid) return *__error();
    return status;
}

/* An existing file is never touched, whatever is in it. */
static int make_bag(void) {
    int error = check_bag();
    if (!error) return 0;
    if (error != NO_FILE) return fail("existing " BAG " is unusable and was left alone; check", error);
    void *library = dlopen(MOBILE_KEYBAG, NOW);
    if (!library) return fail("dlopen MobileKeyBag", *__error());
    create_system_bag *create = (create_system_bag *)dlsym(library, "MKBKeyBagCreateSystem");
    if (!create) return fail("dlsym MKBKeyBagCreateSystem", 0);
    if ((error = create(0, DATA))) return fail("MKBKeyBagCreateSystem", error);
    sync();
    if ((error = check_bag())) return fail("reading the new " BAG, error);
    dprintf(2, "n42 firstboot: system keybag created\n");
    return 0;
}

/* Publishes what the NVRAM driver would have. The kernel takes both from root: IOPlatformExpertDevice
 * its UUID, once, and IOResources anything. What the resource contains does not matter. */
static int publish(void) {
    enum { ASCII = 0x600 };
    static const struct { const char *service, *name, *value; } properties[] = {
        { "IOPlatformExpertDevice", "IOPlatformUUID", PLATFORM_UUID },
        { "IOResources", "IONVRAM", "IONVRAM" },
    };
    void *cf = dlopen(CORE_FOUNDATION, NOW), *io = dlopen(IOKIT, NOW);
    if (!cf || !io) return fail("dlopen IOKit", *__error());
    make_string *string = (make_string *)dlsym(cf, "CFStringCreateWithCString");
    make_matching *matching = (make_matching *)dlsym(io, "IOServiceMatching");
    find_service *find = (find_service *)dlsym(io, "IOServiceGetMatchingService");
    set_property *set = (set_property *)dlsym(io, "IORegistryEntrySetCFProperty");
    if (!string || !matching || !find || !set) return fail("dlsym IOKit", 0);
    int result = 0;
    for (unsigned i = 0; i < sizeof properties / sizeof *properties; i++) {
        unsigned service = find(0, matching(properties[i].service));
        int error = service ? set(service, string(0, properties[i].name, ASCII), string(0, properties[i].value, ASCII)) : -1;
        if (error) result = fail(properties[i].name, error);
    }
    return result;
}

static int prepare_bag(void) {
    if (!check_bag()) return 0;
    int error = mount_data();
    if (error) return fail("mount " DATA, error);
    int result = make_bag();
    if (unmount(DATA, 0) && unmount(DATA, FORCE)) return fail("unmount " DATA, *__error());
    return result;
}

/* Started with an argument. Sleeps in the kernel until the host types a line on the console, which it does
 * when the user presses Stop. launchd waits only for the boot task itself and does not know this process,
 * so it stays. The boot tasks have no connection to launchd, whose own reboot3 fails here with 141; but the
 * kernel lets every process of root do what launchd ends with: it signals all programs, waits for them,
 * unmounts the volumes and switches off. */
static int wait_for_stop(void) {
    char line[16];
    /* Tells the host that it can ask: HVC_STOP in crates/core/src/machine.rs. */
    __asm__ volatile(".inst 0xe144e473" /* hvc #0x4e43 */);
    if (read(0, line, sizeof line) <= 0) return fail("reading the console", *__error());
    reboot(HALT);
    return fail("reboot", *__error());
}

static void start_waiting(void) {
    char *args[] = { PROGRAM, "stop", 0 };
    int pid, error = posix_spawn(&pid, PROGRAM, 0, 0, args, environ);
    if (error) fail("posix_spawn " PROGRAM, error);
}

int main(int count, char **args) {
    (void)args;
    if (count > 1) return wait_for_stop();
    start_waiting();
    /* The system starts without these but not without a keybag, so only the latter is an exit status. */
    publish();
    return prepare_bag();
}
