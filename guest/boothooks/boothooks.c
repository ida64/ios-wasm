/* Starts what packages install to run at every start, as jailbreaks did: the files in /etc/rc.d, and
 * the launchd jobs in /Library/LaunchDaemons. launchd itself reads neither.
 *
 * launchd runs this program, installed as /usr/libexec/rtbuddyd, as its boot task "rtbuddy": after the
 * volumes are mounted and before the first job starts. The task is for a coprocessor that this phone
 * does not have, so the image has no such program. launchd shuts the phone down if the task fails, and
 * waits for it to end. So the work is done by children, which may fail or hang, and this process always
 * succeeds.
 *
 * It does nothing while the system volume is read-only, which it is without Cydia.
 *
 * Under the name launchctl, a link to the same file, it passes requests on to launchd. iOS has no
 * launchctl, and install scripts call it. Only what such scripts need is there. */
typedef unsigned port_t;
typedef void *xpc_t;
struct file_system { unsigned word[16], flags, rest[525]; };
struct entry { unsigned long long inode, seek; unsigned short record, length; unsigned char type; char name[1024]; };
extern char **environ;
extern port_t bootstrap_port, mach_task_self_;
extern const char _xpc_type_dictionary[];
int *__error(void);
void _exit(int);
int close(int);
int closedir(void *);
int dprintf(int, const char *, ...);
int execve(const char *, char *const[], char *const[]);
int fork(void);
int fsync(int);
int getpid(void);
int kill(int, int);
int open(const char *, int, ...);
void *opendir(const char *);
int posix_spawn(int *, const char *, const void *, const void *, char *const[], char *const[]);
int posix_spawnattr_init(void **);
int posix_spawnattr_setflags(void **, short);
struct entry *readdir(void *);
int setsid(void);
int snprintf(char *, unsigned long, const char *, ...);
int statfs(const char *, struct file_system *);
int strcmp(const char *, const char *);
unsigned long strlen(const char *);
char *strrchr(const char *, int);
void sync(void);
int task_for_pid(port_t, int, port_t *);
int task_get_special_port(port_t, int, port_t *);
int task_set_special_port(port_t, int, port_t);
int unlink(const char *);
int usleep(unsigned);
int waitpid(int, int *, int);
xpc_t xpc_array_create(const xpc_t *, unsigned long);
void xpc_array_set_string(xpc_t, unsigned long, const char *);
char *xpc_copy_description(xpc_t);
xpc_t xpc_dictionary_create(const char *const *, const xpc_t *, unsigned long);
long long xpc_dictionary_get_int64(xpc_t, const char *);
unsigned long xpc_dictionary_get_count(xpc_t);
xpc_t xpc_dictionary_get_value(xpc_t, const char *);
void xpc_dictionary_set_bool(xpc_t, const char *, _Bool);
void xpc_dictionary_set_string(xpc_t, const char *, const char *);
void xpc_dictionary_set_uint64(xpc_t, const char *, unsigned long long);
void xpc_dictionary_set_value(xpc_t, const char *, xpc_t);
const void *xpc_get_type(xpc_t);
xpc_t xpc_pipe_create_from_port(port_t, unsigned long long);
int xpc_pipe_routine(xpc_t, xpc_t, xpc_t *);

#define SELF "/usr/libexec/rtbuddyd"
#define SCRIPTS "/etc/rc.d"
#define JOBS "/Library/LaunchDaemons"
/* There from before the first script until launchd has answered. A script that breaks launchd restarts
 * the phone; the start after that leaves the scripts out, once. */
#define UNFINISHED "/private/var/db/n42-boothooks"
enum { READ_ONLY = 1 /* MNT_RDONLY */, NO_HANG = 1, KILLED = 9, CREATE = 0xa01 /* O_WRONLY|O_CREAT|O_EXCL */,
       EXISTS = 17, NO_FILE = 2, OWN_GROUP = 2 /* POSIX_SPAWN_SETPGROUP */, BOOTSTRAP = 4 /* TASK_BOOTSTRAP_PORT */ };
enum { STEP = 20000 /* microseconds */, SCRIPT_STEPS = 1000, ALL_STEPS = 2000, LAUNCHD_STEPS = 600 };

static void say(const char *what, const char *name, int error) { dprintf(2, "n42 boot hooks: %s %s (%d)\n", what, name, error); }

static char *const clean_environment[] = { "PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin", "HOME=/var/root", 0 };

/* Waits for a child for a limited time. Returns 0 if it is still running then. */
static int wait_for(int child, int *status, int steps) {
    for (; waitpid(child, status, NO_HANG) == 0; steps--) {
        if (steps <= 0) return 0;
        usleep(STEP);
    }
    return 1;
}

static void run_script(const char *name) {
    char path[sizeof SCRIPTS + 256];
    snprintf(path, sizeof path, SCRIPTS "/%s", name);
    char *args[] = { path, 0 };
    void *attributes;
    int child, status = 0, error;
    posix_spawnattr_init(&attributes);
    posix_spawnattr_setflags(&attributes, OWN_GROUP);
    if ((error = posix_spawn(&child, path, 0, &attributes, args, clean_environment))) return say("cannot start", path, error);
    if (!wait_for(child, &status, SCRIPT_STEPS)) {
        kill(-child, KILLED);
        waitpid(child, &status, 0);
        return say("took too long and was ended:", path, status);
    }
    say(status ? "failed:" : "finished", path, status);
}

/* Runs the scripts one after the other, sorted by name. */
static void run_scripts(void) {
    static char names[64][256];
    int count = 0;
    void *folder = opendir(SCRIPTS);
    if (!folder) return;
    for (struct entry *e; count < 64 && (e = readdir(folder));) {
        if (e->name[0] == '.' || e->length >= sizeof names[0]) continue;
        int at = count++;
        for (; at && strcmp(names[at - 1], e->name) > 0; at--) __builtin_memcpy(names[at], names[at - 1], sizeof names[0]);
        __builtin_memcpy(names[at], e->name, e->length + 1);
    }
    closedir(folder);
    if (!count) return;
    int mark = open(UNFINISHED, CREATE, 0600);
    if (mark < 0) {
        int error = *__error();
        say(error == EXISTS ? "the last start did not get far enough, so this one leaves out" : "no mark can be made, leaving out", SCRIPTS, error);
        unlink(UNFINISHED);
        return;
    }
    fsync(mark);
    close(mark);
    for (int i = 0; i < count; i++) run_script(names[i]);
}

/* A boot task has no connection to launchd. Its jobs do, and root may look it up there. */
static port_t find_launchd(void) {
    int self = getpid();
    for (int step = 0; step < LAUNCHD_STEPS; step++, usleep(5 * STEP)) {
        for (int pid = self + 1; pid < self + 200; pid++) {
            port_t task, port = 0;
            if (task_for_pid(mach_task_self_, pid, &task) || !task) continue;
            if (!task_get_special_port(task, BOOTSTRAP, &port) && port) return port;
        }
    }
    return 0;
}

static void load_jobs(void) {
    setsid();
    port_t port = find_launchd();
    if (!port) return say("launchd did not start a job; not loaded:", JOBS, 0);
    task_set_special_port(mach_task_self_, BOOTSTRAP, port);
    char *args[] = { "launchctl", "load", JOBS, 0 };
    int child, status = 0, error = posix_spawn(&child, SELF, 0, 0, args, clean_environment);
    if (error) return say("cannot start", SELF, error);
    waitpid(child, &status, 0);
    say(status ? "launchd refused" : "loaded", JOBS, status);
    if (!unlink(UNFINISHED)) sync();
}

static int boot(void) {
    struct file_system root;
    if (statfs("/", &root) || root.flags & READ_ONLY) return 0;
    int child = fork(), status;
    if (!child) { run_scripts(); _exit(0); }
    if (child > 0 && !wait_for(child, &status, ALL_STEPS)) say("still running, continuing without waiting for", SCRIPTS, 0);
    if (!fork()) { load_jobs(); _exit(0); }
    return 0;
}

static int request(int routine, xpc_t message) {
    xpc_dictionary_set_uint64(message, "subsystem", routine >> 8);
    xpc_dictionary_set_uint64(message, "routine", routine);
    /* The system's own domain. */
    xpc_dictionary_set_uint64(message, "type", 1);
    xpc_dictionary_set_uint64(message, "handle", 0);
    xpc_t reply = 0, pipe = xpc_pipe_create_from_port(bootstrap_port, 0);
    int error = pipe ? xpc_pipe_routine(pipe, message, &reply) : -1;
    if (error || !reply) { dprintf(2, "launchctl: launchd does not answer: %d\n", error); return 1; }
    error = (int)xpc_dictionary_get_int64(reply, "error");
    xpc_t errors = xpc_dictionary_get_value(reply, "errors");
    _Bool some = errors && xpc_get_type(errors) == _xpc_type_dictionary && xpc_dictionary_get_count(errors);
    if (error || some) dprintf(2, "launchctl: %s\n", xpc_copy_description(some ? errors : reply));
    return error || some;
}

static int launchctl(int count, char **args) {
    static const struct { const char *name; int routine; } commands[] = { { "load", 800 }, { "unload", 801 }, { "start", 813 }, { "stop", 814 } };
    const char *command = count > 1 ? args[1] : "";
    int routine = 0, first = 2;
    for (unsigned i = 0; i < sizeof commands / sizeof *commands; i++) if (!strcmp(command, commands[i].name)) routine = commands[i].routine;
    xpc_t message = xpc_dictionary_create(0, 0, 0);
    _Bool files = routine == 800 || routine == 801;
    for (; files && first < count && args[first][0] == '-'; first++) {
        if (!strcmp(args[first], "-w")) xpc_dictionary_set_bool(message, routine == 800 ? "enable" : "disable", 1);
        else if (!strcmp(args[first], "-F")) xpc_dictionary_set_bool(message, "force", 1);
        else routine = 0;
    }
    if (!routine || first >= count || (!files && count != 3)) {
        dprintf(2, "This is n42's launchctl. It only knows:\n  load|unload [-w] [-F] PATH...\n  start|stop LABEL\n");
        return 64;
    }
    if (files) {
        xpc_t paths = xpc_array_create(0, 0);
        for (; first < count; first++) xpc_array_set_string(paths, ~0ul, args[first]);
        xpc_dictionary_set_value(message, "paths", paths);
        xpc_dictionary_set_bool(message, routine == 800 ? "legacy-load" : "no-einprogress", 1);
    } else xpc_dictionary_set_string(message, "name", args[2]);
    return request(routine, message);
}

int main(int count, char **args) {
    const char *name = count ? strrchr(args[0], '/') : 0;
    name = name ? name + 1 : count ? args[0] : "";
    return strcmp(name, "launchctl") ? boot() : launchctl(count, args);
}
