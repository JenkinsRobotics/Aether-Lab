/*
STACKS, EPISODE 1 - THE FAST COPY. The same world and the same section equations as stack.py's `Games` and
`play_batched`, written one game at a time in C so that evolution can afford more generations. It is a COPY for
evolution only: no number in the lesson comes from it. stack.py compiles it (cc -O2 -ffp-contract=off) and prints,
for every scored brain, in how many of the 200 test games it gives the same life as the real Universal layers.

Every line follows stack.py; the comments name the Python it copies. Two details that matter for exact agreement:
the eye and the whiskers are single-precision numbers in the Python world (an integer tensor divided by a Python
number gives float32), and sums are added in index order.
*/
#include <math.h>
#include <string.h>

#define S 64
#define E 20
#define MAXS 8
#define MAXN 64
#define MAXIN 160
#define KARMS 3
enum { BAND = 0, LEVEL = 1, ARMS = 2 };
enum { D_KIND, D_N, D_LOOP, D_NSRC, D_SRC0, D_SRC1, D_NIN, D_W, D_R, D_BIAS, D_THR, D_LEAK, D_D, D_FIELDS };

static const int DR[4] = {-1, 0, 1, 0}, DC[4] = {0, 1, 0, -1};
static const double HEALTH = 100.0, DECAY = 0.25, FOOD_TO = 90.0, BONUS_TO = 110.0, POISON = 30.0, BITE = 20.0, BUMP = 5.0,
                    FLOOR = 5.0, STRONG = 10.0, FULL = 30.0, FADE = 8.0;
enum { EVERY = 150, LASTS = 70, STUCK = 10, HUNT_EVERY = 3, REST = 40 };

typedef struct {
    int stamp[S * S];
    int r, c, dir, own, length, ptr, stuck, rest, taken, food, poison, hunter, t, loudest, alive;
    double health, felt, memory[4];
    const long long *seq, *bseq, *colour;
} Game;

static int place(Game *g, int need, int old) {                       /* Games._place */
    for (int i = 0; i < 8 && need; i++) {
        int cand = (int)g->seq[g->ptr % 700];
        g->ptr++;
        old = cand;
        need = g->stamp[cand] > g->own - g->length;
    }
    return old;
}

static void items(const Game *g, int *cells, int *there) {           /* Games.items */
    cells[0] = g->food;
    cells[1] = (int)g->bseq[(g->t / EVERY) % 200];
    cells[2] = g->poison;
    cells[3] = g->hunter;
    there[0] = there[2] = there[3] = 1;
    there[1] = (LASTS - g->t % EVERY > 0) && !g->taken;
}

static int ray(const Game *g, int rel, const int *cells, const int *there, int *body, int *item) {   /* Games._ray */
    int d = (g->dir + rel + 4) % 4;
    for (int k = 1;; k++) {
        int r = g->r + k * DR[d], c = g->c + k * DC[d];
        if (r < 0 || r >= S || c < 0 || c >= S) {
            *body = 0;
            if (item) item[0] = item[1] = item[2] = item[3] = 0;
            return k;
        }
        int idx = r * S + c, any = 0;
        int b = g->stamp[idx] > g->own + 1 - g->length;
        if (item)
            for (int i = 0; i < 4; i++) {
                item[i] = idx == cells[i] && there[i];
                any |= item[i];
            }
        if (b || any) {
            *body = b;
            return k;
        }
    }
}

static void senses(Game *g, double *x) {                             /* Games.senses */
    int cells[4], there[4], item[4], body, nb;
    items(g, cells, there);
    int dist = ray(g, 0, cells, there, &body, item);
    int seen = item[0] | item[1] | item[2] | item[3];
    int first = item[0] ? 0 : item[1] ? 1 : item[2] ? 2 : item[3] ? 3 : 0;
    int col = (int)g->colour[first];
    float fade = 1.0f + (float)dist / 8.0f;                          /* float32 in the Python world */
    x[0] = (float)(seen && col != 1) / fade;
    x[1] = (float)((body && !seen) || (seen && col == 3)) / fade;
    x[2] = (float)(seen && (col == 1 || col == 2)) / fade;
    x[3] = (float)(!seen && !body) / fade;
    double ears[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
    int d2 = (g->dir + 1) % 4;
    for (int i = 0; i < 4; i++) {
        double fr = (double)(cells[i] / S - g->r), fc = (double)(cells[i] % S - g->c);
        double far = sqrt(fr * fr + fc * fc);
        double side = (fr * DR[d2] + fc * DC[d2]) / (far < 1e-9 ? 1e-9 : far);
        double loud = (double)there[i] / (1 + far / FADE);
        int tone = (int)g->colour[i];
        ears[0][tone] += loud * (1 - 0.6 * side) / 1.6;
        ears[1][tone] += loud * (1 + 0.6 * side) / 1.6;
    }
    for (int i = 0; i < 4; i++) {
        x[4 + i] = ears[0][i];
        x[8 + i] = ears[1][i];
    }
    x[12] = 1.0f / (float)ray(g, -1, 0, 0, &nb, 0);                   /* float32 in the Python world */
    x[13] = 1.0f / (float)ray(g, 1, 0, 0, &nb, 0);
    x[14] = g->health / 100;
    x[15] = (g->felt > 0 ? g->felt : 0) / 50;
    x[16] = (-g->felt > 0 ? -g->felt : 0) / 50;
    int loudest = 0;
    double most = ears[0][0] + ears[1][0];
    for (int i = 1; i < 4; i++)
        if (ears[0][i] + ears[1][i] > most) {
            most = ears[0][i] + ears[1][i];
            loudest = i;
        }
    g->loudest = loudest;
    for (int s = 0; s < 2; s++) {
        double a = 0;
        for (int i = 0; i < 4; i++) a += ears[s][i] * g->memory[i];
        x[17 + s] = a;
    }
    x[19] = (double)seen * g->memory[col] / (double)fade;
}

static double hurt(double h, double amount, int who) {
    double low = h - amount < FLOOR ? FLOOR : h - amount;
    return who ? (h < low ? h : low) : h;
}

static void step(Game *g, int turn, int mem_on, double *hsum, double *life) {   /* Games.step */
    int mover = g->alive && g->stuck == 0;
    if (mover) g->dir = (g->dir + turn + 4) % 4;
    int r = g->r + DR[g->dir], c = g->c + DC[g->dir];
    int out = r < 0 || r >= S || c < 0 || c >= S;
    int rr = r < 0 ? 0 : r >= S ? S - 1 : r, cc = c < 0 ? 0 : c >= S ? S - 1 : c;
    int idx = rr * S + cc;
    int crash = out || g->stamp[idx] > g->own + 1 - g->length;
    int go = mover && !crash;
    g->t++;
    if (g->t % EVERY == 0) g->taken = 0;
    if (go) {
        g->own++;
        g->r = r;
        g->c = c;
        g->stamp[idx] = g->own;
    }
    int cells[4], there[4], e[3];
    items(g, cells, there);
    for (int i = 0; i < 3; i++) e[i] = go && there[i] && cells[i] == idx;
    double old = g->health, h = old;
    if (e[0] && h < FOOD_TO) h = FOOD_TO;
    if (e[1] && h < BONUS_TO) h = BONUS_TO;
    h = hurt(hurt(h, POISON, e[2]), BUMP, mover && crash);
    int hr = g->hunter / S, hc = g->hunter % S;
    int dr = g->r - hr, dc = g->c - hc;
    int hunt = g->alive && g->rest == 0 && g->t % HUNT_EVERY == 0;
    int rows = (dr < 0 ? -dr : dr) >= (dc < 0 ? -dc : dc);
    if (hunt && rows) hr += (dr > 0) - (dr < 0);
    if (hunt && !rows) hc += (dc > 0) - (dc < 0);
    g->hunter = hr * S + hc;
    int ar = g->r - hr, ac = g->c - hc;
    int bite = g->alive && g->rest == 0 && (ar < 0 ? -ar : ar) + (ac < 0 ? -ac : ac) <= 1;
    h = hurt(h, BITE, bite);
    g->rest = bite ? REST : (g->rest > 0 ? g->rest - 1 : 0);
    g->felt = h - old;
    if (mem_on && fabs(g->felt) >= STRONG) {
        double m = g->felt / FULL;
        g->memory[g->loudest] = m < -1 ? -1 : m > 1 ? 1 : m;
    }
    g->health = h - DECAY;
    g->stuck = e[2] ? STUCK : (g->stuck > 0 ? g->stuck - 1 : 0);
    g->length += e[0] + 2 * e[1];
    g->taken |= e[1];
    g->food = place(g, e[0], g->food);
    g->poison = place(g, e[2], g->poison);
    g->alive = g->alive && g->health > 0;
    if (g->alive) {
        *life += 1;
        *hsum += g->health;
    }
}

static double dot(const double *w, const double *x, int n) {
    double a = 0;
    for (int i = 0; i < n; i++) a += w[i] * x[i];
    return a;
}

/* nb brains x ng games (brain p plays games 0 .. ng-1, the same games for every brain). desc: nsec x D_FIELDS ints
   (stack.py `pack`); par: nb x npar doubles, weights already times the scale. -> life, hsum: nb x ng. */
void play(int nb, int ng, int max_moves, int ticks, int mem_on, int nsec, const int *desc, int npar, const double *par,
          const long long *seq, const long long *bseq, const long long *dir, const long long *colour, const long long *hunter,
          double *life, double *hsum) {
    static Game g;
    int motor = nsec - 1;
    for (int p = 0; p < nb; p++) {
        const double *q = par + (long)p * npar;
        for (int j = 0; j < ng; j++) {
            double *lf = life + (long)p * ng + j, *hs = hsum + (long)p * ng + j;
            *lf = *hs = 0;
            for (int i = 0; i < S * S; i++) g.stamp[i] = -1000000000;
            g.r = g.c = S / 2;
            g.stamp[(S / 2) * S + S / 2] = 0;
            g.dir = (int)dir[j];
            g.hunter = (int)hunter[j];
            g.seq = seq + (long)j * 700;
            g.bseq = bseq + (long)j * 200;
            g.colour = colour + (long)j * 4;
            g.own = g.ptr = g.stuck = g.rest = g.taken = g.t = g.loudest = 0;
            g.length = 3;
            g.alive = 1;
            g.health = HEALTH;
            g.felt = 0;
            memset(g.memory, 0, sizeof g.memory);
            g.food = place(&g, 1, 0);
            g.poison = place(&g, 1, 0);
            double v[MAXS][MAXN] = {{0}}, z[MAXS][MAXN] = {{0}}, zn[MAXS][MAXN], xi[MAXS][KARMS][MAXN] = {{{0}}};
            double drive[MAXS][KARMS][MAXN], x[E], buf[MAXIN];
            for (int move = 0; move < max_moves && g.alive; move++) {
                senses(&g, x);
                for (int s = 0; s < nsec; s++) {                      /* a section that reads only the senses: its sum is the same on all ticks */
                    const int *d = desc + s * D_FIELDS;
                    if (d[D_NSRC] == 1 && d[D_SRC0] < 0) {
                        int k = d[D_KIND] == ARMS ? KARMS : 1;
                        for (int h = 0; h < d[D_N]; h++)
                            for (int a = 0; a < k; a++) drive[s][a][h] = dot(q + d[D_W] + (h * k + a) * E, x, E);
                    }
                }
                double sum = 0;
                for (int tick = 0; tick < ticks; tick++) {
                    for (int s = 0; s < nsec; s++) {
                        const int *d = desc + s * D_FIELDS;
                        int n = d[D_N], kind = d[D_KIND], nin = d[D_NIN], sensed = d[D_NSRC] == 1 && d[D_SRC0] < 0;
                        if (!sensed) {
                            int at = 0;
                            for (int i = 0; i < d[D_NSRC]; i++) {
                                int src = d[D_SRC0 + i], m = desc[src * D_FIELDS + D_N];
                                memcpy(buf + at, z[src], m * sizeof(double));
                                at += m;
                            }
                        }
                        for (int h = 0; h < n; h++) {
                            double inp;
                            if (kind == ARMS) {
                                double a = 0;
                                for (int k = 0; k < KARMS; k++) {
                                    double dk = q[d[D_D] + k];
                                    xi[s][k][h] = dk * xi[s][k][h] + (1 - dk) * drive[s][k][h];
                                    a += xi[s][k][h];
                                }
                                inp = a + q[d[D_BIAS] + h];
                            } else
                                inp = (sensed ? drive[s][0][h] : dot(q + d[D_W] + h * nin, buf, nin)) + q[d[D_BIAS] + h];
                            if (kind == LEVEL) {
                                zn[s][h] = inp > 0 ? inp : 0;
                                continue;
                            }
                            if (d[D_LOOP]) inp += dot(q + d[D_R] + h * n, z[s], n);
                            double leak = q[d[D_LEAK] + h], thr = q[d[D_THR] + h];
                            v[s][h] = leak * v[s][h] + (1 - leak) * inp;
                            zn[s][h] = (double)(v[s][h] > thr) - (double)(v[s][h] < -thr);
                        }
                    }
                    for (int s = 0; s < nsec; s++) memcpy(z[s], zn[s], desc[s * D_FIELDS + D_N] * sizeof(double));
                    sum += z[motor][0];
                }
                step(&g, (sum > 0) - (sum < 0), mem_on, hs, lf);
            }
        }
    }
}
