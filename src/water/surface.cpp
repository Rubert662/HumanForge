#include "water/surface.hpp"

#include <glm/common.hpp>
#include <glm/geometric.hpp>
#include <glm/vec2.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <vector>

namespace engine::water {
namespace {

using std::abs;
using std::clamp;
using std::max;
using std::sin;
using std::sqrt;
using std::floor;
using std::min;
using std::cos;
using std::exp;
using std::pow;
using std::sinh;
using std::tanh;
#include "../../shaders/common/ocean.glsl"

constexpr int index(int x, int z) {
    return std::clamp(z, 0, rows - 1) * columns + std::clamp(x, 0, columns - 1);
}

glm::vec2 fractions(const Basin& pool, glm::vec3 point) {
    return {(point.x - pool.minimum.x) / (pool.maximum.x - pool.minimum.x),
        (point.z - pool.minimum.z) / (pool.maximum.z - pool.minimum.z)};
}

} // namespace

std::optional<float> Surface::height(glm::vec3 point) const {
    const auto uv = fractions(basin_, point);
    if (uv.x < 0.0F || uv.x > 1.0F || uv.y < 0.0F || uv.y > 1.0F) {
        return std::nullopt;
    }
    const auto cell = uv * glm::vec2(columns - 1, rows - 1);
    const int x = static_cast<int>(cell.x);
    const int z = static_cast<int>(cell.y);
    const auto first = std::lerp(heights_[index(x, z)], heights_[index(x + 1, z)], cell.x - static_cast<float>(x));
    const auto last = std::lerp(heights_[index(x, z + 1)], heights_[index(x + 1, z + 1)], cell.x - static_cast<float>(x));
    float level = basin_.maximum.y + std::lerp(first, last, cell.y - static_cast<float>(z));
    if (!regional() && basin_.swell > 0.0F) {
        level += basin_.swell * oceanSwell(point.x,point.z,elapsed());
    }
    const float amplitude = wakeAmplitude();
    if (amplitude > 0.0F) {
        const glm::vec2 delta(point.x - splash_.position.x, point.z - splash_.position.z);
        const float offset = glm::length(delta) - 3.8F * splash_.age;
        level += amplitude * std::exp(-offset * offset * 1.6F) * std::cos(offset * 5.0F);
    }
    for (const auto& trail : trails) {
        const float speed = glm::length(trail.forward);
        if (trail.strength <= 0 || speed < .001F || trail.halfWidth <= 0 || trail.length <= 0) { continue; }
        const auto axis = trail.forward / speed;
        const auto delta = glm::vec2(point.x,point.z) - trail.bow;
        const float aft = -glm::dot(axis,delta);
        if (aft <= 0 || aft >= trail.length) { continue; }
        const float side = std::abs(axis.x*delta.y - axis.y*delta.x);
        const float d = side - (.35F*trail.halfWidth + .34F*aft);
        const float spread = .62F + .046F*aft;
        if (std::abs(d) > 3*spread) { continue; }
        const float u = std::min(1.0F,aft/trail.halfWidth);
        const float envelope = u*(1-aft/trail.length);
        level += .13F*std::min(1.0F,trail.strength)*envelope*std::cos(3.4F*d)*std::exp(-d*d/(spread*spread));
    }
    if (regional()) {
        const auto h=stage(point.x,point.z),c=current(point.x,point.z);
        const float depth=basin_.maximum.y+h.x-floorHeight(point.x,point.z);
        level+=(live()?detail(point.x,point.z,1,{h.x,0}).x:h.x+detail(point.x,point.z,1).x)+regionalWave(point.x,point.z,elapsed(),wind.x,wind.y,c.x,c.y,h.y,depth,
            basin_.swell,swellCoast(point.x,point.z).x)+breaker(point.x,point.z).elevation;
    } else if (!basin_.chart.empty()) {
        const float depth = basin_.maximum.y - floorHeight(point.x,point.z);
        const float phase = shorePhase(point.x,point.z,elapsed(),depth);
        level = basin_.maximum.y + shoalDisplacement(level-basin_.maximum.y,basin_.swell,phase,depth);
    }
    if (surf && !basin_.chart.empty()) {
        const float sea = basin_.maximum.y;
        level = sea + coastLevel(level-sea,point.x,point.z-shoreZ,elapsed(),
            sea-floorHeight(point.x,point.z),elapsed()-surgeStart);
    }
    return level;
}

glm::vec2 Surface::layer(const std::vector<glm::vec2>& data,float x,float z) const {
    const auto cell=(glm::vec2(x,z)-basin_.chartOrigin)/basin_.chartSpacing;
    const float u=std::clamp(cell.x,0.f,float(chartSide_-1));
    const float v=std::clamp(cell.y,0.f,float(chartSide_-1));
    const int i=std::min(int(u),chartSide_-2),j=std::min(int(v),chartSide_-2);
    const auto* p=data.data()+j*chartSide_+i;
    const float a=u-float(i), b=v-float(j);
    return (1-b)*((1-a)*p[0]+a*p[1])+b*((1-a)*p[chartSide_]+a*p[chartSide_+1]);
}
float Surface::weather(float x,float z) const {return regional()?regionalFront(x,z,elapsed()):0.f;}
glm::vec2 Surface::stage(float x,float z) const {
    return regional()?layer(basin_.stages,x,z):glm::vec2(0,1);
}
glm::vec2 Surface::detail(float x,float z,int channel,glm::vec2 fallback) const {
    if(basin_.reach.empty())return fallback;
    auto q=(glm::vec2(x,z)-basin_.reachOrigin)/basin_.reachStep;
    const int width=basin_.reachWidth;
    const float edge=std::min({q.x,q.y,float(width-1)-q.x,float(basin_.reachHeight-1)-q.y});
    if(edge<=0)return fallback;
    const int i=int(q.x),j=int(q.y);
    const int n=basin_.reachChannels;
    const auto* v=basin_.reach.data()+n*(i+j*width)+channel;
    float a=q.x-float(i),b=q.y-float(j);
    const auto val=(1-b)*((1-a)*v[0]+a*v[n])+b*((1-a)*v[n*width]+a*v[n*width+n]);
    return fallback+(val-fallback)*std::min(1.f,edge*.05f);
}
glm::vec2 Surface::current(float x,float z) const {
    if(live())return detail(x,z,0,layer(basin_.currents,x,z));
    return regional()?detail(x,z,0,layer(basin_.currents,x,z))*(.84f+.32f*weather(x,z)):glm::vec2(0);
}

namespace {
// Uniform cubic B-spline weights and their derivatives.
void bspline(float t,float* w,float* d){
    const float u=1.f-t;
    w[0]=u*u*u/6.f; w[1]=(3.f*t*t*t-6.f*t*t+4.f)/6.f;
    w[2]=(-3.f*t*t*t+3.f*t*t+3.f*t+1.f)/6.f; w[3]=t*t*t/6.f;
    d[0]=-.5f*u*u; d[1]=.5f*(3.f*t*t-4.f*t); d[2]=.5f*(-3.f*t*t+2.f*t+1.f); d[3]=.5f*t*t;
}
}

glm::vec4 Surface::swellAt(float x,float z) const {
    const int m=swellSide();
    if(basin_.swellField.empty()||m<4)return {};
    const float spacing=basin_.chartSpacing*float(swellStride);
    const auto q=(glm::vec2(x,z)-basin_.chartOrigin)/spacing;
    const float fx=std::floor(q.x),fz=std::floor(q.y);
    float wx[4],dx[4],wz[4],dz[4];
    bspline(q.x-fx,wx,dx);bspline(q.y-fz,wz,dz);
    glm::vec4 out{};
    for(int j=0;j<4;++j){
        const int z0=std::clamp(int(fz)-1+j,0,m-1);
        for(int i=0;i<4;++i){
            const int x0=std::clamp(int(fx)-1+i,0,m-1);
            const auto v=basin_.swellField[size_t(z0)*m+x0];
            out.x+=wx[i]*wz[j]*v.x;
            out.y+=dx[i]*wz[j]*v.x;
            out.z+=wx[i]*dz[j]*v.x;
            out.w+=wx[i]*wz[j]*v.y;
        }
    }
    out.y/=spacing;out.z/=spacing;
    return out;
}

glm::vec2 Surface::swellCoast(float x,float z) const {
    const int m=swellSide();
    if(basin_.swellField.empty()||m<2)return {1.f,0.f};
    const float spacing=basin_.chartSpacing*float(swellStride);
    const auto q=glm::clamp((glm::vec2(x,z)-basin_.chartOrigin)/spacing,glm::vec2(0),glm::vec2(float(m-1)));
    const int i=std::min(int(q.x),m-2),j=std::min(int(q.y),m-2);
    const float a=q.x-float(i),b=q.y-float(j);
    const auto* p=basin_.swellField.data()+size_t(m)*m+size_t(j)*m+i;
    return (1-b)*((1-a)*p[0]+a*p[1])+b*((1-a)*p[m]+a*p[m+1]);
}

float Surface::foamOffsetAt(float x,float z){return foamOffset(x,z);}
float Surface::foamAgeAt(float offset,float t,int layer){return foamAge(offset,t,layer);}

int Surface::kind(float x,float z) const {
    if(!regional())return waterLake;
    const auto c=current(x,z);
    return waterKind(stage(x,z).y,std::sqrt(c.x*c.x+c.y*c.y));
}

Surface::Breaker Surface::breaker(float x,float z) const {
    Breaker b;
    if(!regional()||basin_.swellField.empty())return b;
    const auto h=stage(x,z);
    const float sea=swellRamp(.18f,.3f,h.y);
    if(sea<=0.f)return b;
    // A thin swash layer carries the surf across the chart's waterline, which
    // the finer terrain mesh does not follow exactly.
    const float raw=basin_.maximum.y+h.x-floorHeight(x,z);
    if(raw<=-.6f)return b;
    b.depth=std::max(raw,0.f)+.25f;
    const auto s=swellAt(x,z);
    const auto coast=swellCoast(x,z);
    const float t=elapsed();
    b.h0=sea*swellRamp(-.6f,.25f,raw)*swellDeepHeight(basin_.swell,s.w,wind.x,wind.y,s.x+t/swellPeriod,x,z,t);
    b.elevation=swellElevation(s.x,b.h0,b.depth,t);
    const float wavelength=1.f/std::max(1e-4f,std::sqrt(s.y*s.y+s.z*s.z));
    b.d=-swellPhase(s.x,t)*wavelength;
    b.curl=swellCurl(b.h0,b.depth,coast.y);
    b.relief=swellRelief(b.elevation,b.h0,b.depth);
    return b;
}

// Phase of a long-period swell that enters across the upwind edges of the
// chart and spreads over the water by first arrival (Huygens), with the local
// wavenumber from the depth. Crests bend around headlands into bays and onto
// lee shores. Land receives extrapolated phase only so interpolation stays
// smooth at the coast.
void Surface::buildSwell(){
    const int n=chartSide_;
    if(n<9)return;
    const int g=(n-1)/2+1;                 // 2x chart spacing
    const float step=2.f*basin_.chartSpacing;
    const size_t cells=size_t(g)*g;
    std::vector<float> depth(cells),slope(cells,0.f),exposure(cells);
    for(int j=0;j<g;++j)for(int i=0;i<g;++i){
        const size_t k=size_t(2*j)*n+2*i;
        depth[size_t(j)*g+i]=basin_.maximum.y+basin_.stages[k].x-basin_.chart[k].x;
        exposure[size_t(j)*g+i]=basin_.stages[k].y;
    }
    for(int j=1;j<g-1;++j)for(int i=1;i<g-1;++i){
        const size_t k=size_t(j)*g+i;
        const float sx=(depth[k+1]-depth[k-1])/(2*step),sz=(depth[k+g]-depth[k-g])/(2*step);
        slope[k]=std::min(.5f,std::sqrt(sx*sx+sz*sz));
    }
    auto wet=[&](size_t k){return depth[k]>.05f;};
    auto number=[&](float d){return swellNumber(std::max(d,.3f))/6.2831853f;}; // cycles per metre
    glm::vec2 dir=glm::length(basin_.wind)>.01f?glm::normalize(basin_.wind):glm::vec2(0,1);
    const float inf=std::numeric_limits<float>::infinity();
    std::vector<float> phase(cells,inf);
    using Item=std::pair<float,uint32_t>;
    std::priority_queue<Item,std::vector<Item>,std::greater<Item>> open;
    auto at=[&](int i,int j){return basin_.chartOrigin+glm::vec2(float(i),float(j))*step;};
    // Plane wave on the edges the swell crosses inward.
    for(int j=0;j<g;++j)for(int i=0;i<g;++i){
        if(i!=0&&j!=0&&i!=g-1&&j!=g-1)continue;
        const size_t k=size_t(j)*g+i;
        if(!wet(k)||exposure[k]<.2f)continue;
        glm::vec2 inward{i==0?1.f:i==g-1?-1.f:0.f,j==0?1.f:j==g-1?-1.f:0.f};
        if(glm::dot(glm::normalize(inward),dir)<.15f)continue;
        phase[k]=glm::dot(at(i,j),dir)*number(depth[k]);
        open.push({phase[k],uint32_t(k)});
    }
    static constexpr int stencil[16][2]={{1,0},{-1,0},{0,1},{0,-1},{1,1},{1,-1},{-1,1},{-1,-1},
        {2,1},{2,-1},{-2,1},{-2,-1},{1,2},{1,-2},{-1,2},{-1,-2}};
    std::vector<uint8_t> reached(cells,0);
    auto march=[&](bool fill){
        while(!open.empty()){
            const auto [value,k]=open.top();open.pop();
            if(value>phase[k])continue;
            const int i=int(k%g),j=int(k/g);
            for(const auto& s:stencil){
                const int a=i+s[0],b=j+s[1];
                if(a<0||b<0||a>=g||b>=g)continue;
                const size_t q=size_t(b)*g+a;
                if(!fill&&!wet(q))continue;
                if(fill&&reached[q])continue;
                // A knight move passes between two cells; require them wet too.
                if(!fill&&(std::abs(s[0])+std::abs(s[1])>1)){
                    const int si=s[0]>0?1:s[0]<0?-1:0,sj=s[1]>0?1:s[1]<0?-1:0;
                    if(!wet(size_t(j+sj)*g+i+si)||!wet(size_t(j)*g+i+si)||!wet(size_t(j+sj)*g+i))continue;
                }
                const float length=step*std::sqrt(float(s[0]*s[0]+s[1]*s[1]));
                const float kq=wet(q)?number(depth[q]):number(.3f);
                const float next=value+length*.5f*(number(std::max(depth[k],.3f))+kq);
                if(next<phase[q]){phase[q]=next;open.push({next,uint32_t(q)});}
            }
        }
    };
    march(false);
    for(size_t k=0;k<cells;++k){
        reached[k]=std::isfinite(phase[k])?1:0;
        if(reached[k])open.push({phase[k],uint32_t(k)});
    }
    march(true);
    for(auto& v:phase)if(!std::isfinite(v))v=0.f;
    // Sheltering: waves that turned away from the incoming direction have
    // lost energy by diffraction around the coast.
    std::vector<float> shelter(cells,0.f),fetch(cells,0.f);
    for(int j=1;j<g-1;++j)for(int i=1;i<g-1;++i){
        const size_t k=size_t(j)*g+i;
        if(!reached[k]||exposure[k]<.2f)continue;
        glm::vec2 grad{phase[k+1]-phase[k-1],phase[k+g]-phase[k-g]};
        if(glm::length(grad)<1e-6f)continue;
        const float align=glm::dot(glm::normalize(grad),dir);
        shelter[k]=.18f+.82f*swellRamp(-.35f,.9f,align);
    }
    // Fetch-limited wind sea: distance to land upwind, up to 3 km.
    for(int j=0;j<g;++j)for(int i=0;i<g;++i){
        const size_t k=size_t(j)*g+i;
        if(!wet(k))continue;
        float x=float(i),z=float(j),run=0.f;
        while(run<3000.f){
            x-=dir.x;z-=dir.y;run+=step;
            const int a=int(std::lround(x)),b=int(std::lround(z));
            if(a<0||b<0||a>=g||b>=g){run=3000.f;break;}
            if(!wet(size_t(b)*g+a))break;
        }
        fetch[k]=std::sqrt(std::min(run,3000.f)/3000.f);
    }
    // Average over wet cells only, then carry the coastal value onto land so
    // interpolation at the waterline does not pull in dry zeros.
    std::vector<float> weight(cells);
    for(size_t k=0;k<cells;++k)weight[k]=wet(k)&&exposure[k]>=.2f?1.f:0.f;
    auto blur=[&](std::vector<float>& v,int passes){
        std::vector<float> a(cells),w(cells),t(cells),tw(cells);
        for(size_t k=0;k<cells;++k){a[k]=v[k]*weight[k];w[k]=weight[k];}
        for(int p=0;p<passes;++p){
            for(int j=0;j<g;++j)for(int i=0;i<g;++i){
                float sum=0,sw=0;
                for(int o=-1;o<=1;++o){const size_t q=size_t(j)*g+std::clamp(i+o,0,g-1);sum+=a[q];sw+=w[q];}
                t[size_t(j)*g+i]=sum/3.f;tw[size_t(j)*g+i]=sw/3.f;}
            for(int j=0;j<g;++j)for(int i=0;i<g;++i){
                float sum=0,sw=0;
                for(int o=-1;o<=1;++o){const size_t q=size_t(std::clamp(j+o,0,g-1))*g+i;sum+=t[q];sw+=tw[q];}
                a[size_t(j)*g+i]=sum/3.f;w[size_t(j)*g+i]=sw/3.f;}
        }
        for(size_t k=0;k<cells;++k)v[k]=w[k]>1e-4f?a[k]/w[k]:-1.f;
        // Extend into cells the blur did not reach.
        for(int pass=0;pass<64;++pass){
            bool open=false;
            for(int j=0;j<g;++j)for(int i=0;i<g;++i){
                const size_t k=size_t(j)*g+i;
                if(v[k]>=0.f)continue;
                float sum=0;int n=0;
                for(int o=0;o<4;++o){
                    const int a2=i+(o==0)-(o==1),b2=j+(o==2)-(o==3);
                    if(a2<0||b2<0||a2>=g||b2>=g)continue;
                    const float x=v[size_t(b2)*g+a2];
                    if(x>=0.f){sum+=x;++n;}
                }
                if(n)t[k]=sum/float(n);else{t[k]=-1.f;open=true;}
            }
            for(size_t k=0;k<cells;++k)if(v[k]<0.f)v[k]=t[k];
            if(!open)break;
        }
        for(auto& x:v)x=std::max(x,0.f);
    };
    blur(shelter,4);blur(fetch,3);blur(slope,2);
    const int m=swellSide();
    basin_.swellField.assign(2*size_t(m)*m,glm::vec2(0));
    for(int j=0;j<m;++j)for(int i=0;i<m;++i){
        const int w=swellStride/2;
        const size_t k=size_t(std::min(w*j,g-1))*g+std::min(w*i,g-1);
        basin_.swellField[size_t(j)*m+i]={-phase[k],shelter[k]};
        basin_.swellField[size_t(m)*m+size_t(j)*m+i]={std::max(fetch[k],.08f),slope[k]};
    }
}

glm::vec2 Surface::seabed(float x, float z) const {
    if (!basin_.chart.empty()) {
        const auto cell = (glm::vec2(x,z) - basin_.chartOrigin) / basin_.chartSpacing;
        const auto u = std::clamp(cell.x, 0.0F, float(chartSide_-1));
        const auto v = std::clamp(cell.y, 0.0F, float(chartSide_-1));
        const int i = std::min(int(u),chartSide_-2), j = std::min(int(v),chartSide_-2);
        const float a = u - float(i), b = v - float(j);
        const auto* p = basin_.chart.data() + j * chartSide_ + i;
        // Match the two seabed triangles, including their diagonal.
        return a >= b ? (1-a)*p[0] + (a-b)*p[1] + b*p[chartSide_+1]
                      : (1-b)*p[0] + (b-a)*p[chartSide_] + a*p[chartSide_+1];
    }
    if (basin_.floor.empty()) { return {basin_.minimum.y,0}; }
    const auto next = std::ranges::upper_bound(basin_.floor, x, {}, &glm::vec2::x);
    if (next == basin_.floor.begin()) { return {next->y,0}; }
    if (next == basin_.floor.end()) { return {basin_.floor.back().y,0}; }
    const auto& first = *(next - 1);
    return {std::lerp(first.y, next->y, (x - first.x) / (next->x - first.x)),0};
}

bool Surface::contains(glm::vec3 point) const {
    const auto level = height(point);
    if (!level || point.y < floorHeight(point.x,point.z)) return false;
    if(regional()){
        const auto h=stage(point.x,point.z);
        const float depth=basin_.maximum.y+h.x-floorHeight(point.x,point.z);
        (void)depth;
        const auto b=breaker(point.x,point.z);
        const float field=point.y-*level;
        return breakerShell(field,b.d,b.curl,field+b.relief,point.x,point.z,elapsed())<0.F;
    }
    if (!surf || basin_.chart.empty()) return point.y < *level;
    return rollerField(point.y-*level,point.x,point.y-basin_.maximum.y,
        point.z-shoreZ,elapsed(),elapsed()-surgeStart) < 0.F;
}

float Surface::coastCurrent(glm::vec3 point) const {
    if (!surf || basin_.chart.empty()) return 0.F;
    const float z = point.z-shoreZ;
    const float d = crestOffset(point.x,z,elapsed());
    const float face = rollerRadius(point.x,z-d,elapsed()) * coastFade((6.F-std::abs(d))*.23F);
    const float age = plungeAge(point.x,z-d);
    const float front = d-plungeFoot(point.x,age);
    const float push = plungeEnergy(age)*coastFade((5.F-std::abs(front))*.28F);
    return 2.9F*face + 1.9F*push + .74F*boreHeight(point.x,z,elapsed()-surgeStart);
}

// A compact wake remains visible even when an impact falls between widely spaced grid cells.
float Surface::wakeAmplitude() const {
    if (basin_.swell <= 0.0F || splash_.age >= 2.4F) { return 0.0F; }
    const float fade = 1.0F - splash_.age / 2.4F;
    return 0.24F * splash_.strength * fade * fade;
}

void Surface::disturb(glm::vec3 point, float strength) {
    if (!height(point)) { return; }
    if (std::abs(strength) >= 0.22F) { splash_ = {point, std::min(std::abs(strength), 1.0F), 0.0F}; }
    const auto uv = fractions(basin_, point);
    const auto size = glm::vec2(basin_.maximum.x - basin_.minimum.x, basin_.maximum.z - basin_.minimum.z);
    std::array<float, columns * rows> impulse{};
    float total = 0.0F;
    for (int z = 0; z < rows; ++z) {
        for (int x = 0; x < columns; ++x) {
            const auto delta = (glm::vec2(static_cast<float>(x) / (columns - 1),
                static_cast<float>(z) / (rows - 1)) - uv) * size;
            const auto weight = std::max(0.0F, 1.0F - glm::dot(delta, delta) / (0.75F * 0.75F));
            impulse[index(x, z)] = weight * weight;
            total += impulse[index(x, z)];
        }
    }
    const float mean = total / static_cast<float>(impulse.size());
    for (size_t i = 0; i < impulse.size(); ++i) {
        velocity_[i] += strength * (impulse[i] - mean);
    }
}

void Surface::step(float seconds) {
    elapsed_ += seconds;
    // Integrate only new motion. Editing the speed cannot rewind the cloud.
    particleTime_ += static_cast<double>(seconds) * suspension.z;
    splash_.age += seconds;
    const float dx = (basin_.maximum.x - basin_.minimum.x) / (columns - 1);
    const float dz = (basin_.maximum.z - basin_.minimum.z) / (rows - 1);
    // The Courant limit keeps this integration stable for smaller authored basins.
    const float speed = std::min(2.4F, 0.58F * std::min(dx, dz) / seconds);
    const float damping = std::exp(-0.83F * seconds);
    for (int z = 0; z < rows; ++z) {
        for (int x = 0; x < columns; ++x) {
            const auto cell = index(x, z);
            const auto h = heights_[cell];
            const auto laplacian = (heights_[index(x - 1, z)] + heights_[index(x + 1, z)] - 2.0F * h) / (dx * dx)
                + (heights_[index(x, z - 1)] + heights_[index(x, z + 1)] - 2.0F * h) / (dz * dz);
            velocity_[cell] = (velocity_[cell] + speed * speed * laplacian * seconds) * damping;
        }
    }
    for (size_t i = 0; i < heights_.size(); ++i) {
        heights_[i] += velocity_[i] * seconds;
    }
}

} // namespace engine::water
