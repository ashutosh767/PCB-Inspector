// joint.js - the close-up solder joints in the defect section. Every shape is a distance formula
// evaluated per pixel, which is what lets the solder flow like liquid from a good joint to a bad one.
"use strict";
window.createJoint = function (canvas) {
  const gl = canvas.getContext("webgl2", { antialias: false, alpha: true, premultipliedAlpha: true });
  if (!gl) return null;
  const FS = `#version 300 es
precision highp float;out vec4 o;
uniform vec2 uRes;uniform vec3 uEye,uTgt;uniform float uTime;
uniform float solder,bridge,excess,cold,lift,balls,miss,tomb,yaw,off,diode,flip;
float smin(float a,float b,float k){k=max(k,.0001);float h=max(k-abs(a-b),0.)/k;return min(a,b)-h*h*k*.25;}
float box(vec3 p,vec3 b,float r){vec3 q=abs(p)-b+r;return length(max(q,0.))+min(max(q.x,max(q.y,q.z)),0.)-r;}
float seg(vec2 p,vec2 a,vec2 b){vec2 d=b-a;return length(p-a-d*clamp(dot(p-a,d)/dot(d,d),0.,1.));}
float ell(vec3 p,vec3 r){float k=length(p/r);return k*(k-1.)/max(length(p/(r*r)),.001);}
mat2 R(float a){float c=cos(a),s=sin(a);return mat2(c,-s,s,c);}
float hash(vec3 p){p=fract(p*.3183+.1);p*=17.;return fract(p.x*p.y*p.z*(p.x+p.y+p.z));}
float noise(vec3 x){vec3 i=floor(x),f=fract(x);f=f*f*(3.-2.*f);return mix(mix(mix(hash(i),hash(i+vec3(1,0,0)),f.x),mix(hash(i+vec3(0,1,0)),hash(i+vec3(1,1,0)),f.x),f.y),mix(mix(hash(i+vec3(0,0,1)),hash(i+vec3(1,0,1)),f.x),mix(hash(i+vec3(0,1,1)),hash(i+vec3(1,1,1)),f.x),f.y),f.z);}
// materials: 1 board, 2 pad, 3 leg / end cap, 4 solder, 5 chip body, 6 small-part body
vec2 U(vec2 a,vec2 b){return a.x<b.x?a:b;}
vec2 pins(vec3 p){
  vec2 d=vec2(box(p-vec3(0,.98,-1.95),vec3(2.15,.72,1.55),.09),5.);
  float id=clamp(floor(p.x+2.),0.,3.)-1.5;vec3 q=p;q.x-=id;
  float up=(id<-.4&&id>-.6)?lift:0.;vec3 l=q;l.y-=up*.42*smoothstep(-.4,.8,l.z);
  vec2 s=l.zy;float g=min(min(seg(s,vec2(-.7,.92),vec2(-.18,.92)),seg(s,vec2(-.18,.92),vec2(.16,.16))),seg(s,vec2(.16,.16),vec2(.78,.12)))-.075;
  vec2 w=vec2(g,abs(l.x)-.19);float leg=min(max(w.x,w.y),0.)+length(max(w,0.))-.02;
  float pad=box(q-vec3(0,.02,.56),vec3(.3,.04,.74),.03);
  float k=.55*solder,f=smin(leg,pad,k);
  if(solder>.05)f=smin(f,ell(q-vec3(0,.03,.62),vec3(.27,.02+.17*solder,.62)),.12);
  if(cold>.01)f=min(f,smin(f,ell(q-vec3(.04,.12,.6),vec3(.33,.3*cold+.01,.5)),.12)+(noise(q*9.+id*7.)-.5)*.13*cold);
  if(excess>.01)f=smin(f,ell(q-vec3(0,.26,.52),vec3(.44,.52,.56)*excess),.16*excess);
  if(bridge>.01){vec3 b=p-vec3(0,.17,.52);float h=ell(vec3(b.x,b.y,b.z),vec3(.74*bridge,.27*bridge,.42*bridge));f=smin(f,h,.24*bridge);}
  float base=min(leg,pad);
  d=U(d,vec2(f,f<base-.006?4.:(pad<leg?2.:3.)));
  if(balls>.01){d=U(d,vec2(length(p-vec3(-1.02,.2,2.05))-.21*balls,4.));d=U(d,vec2(length(p-vec3(.35,.13,2.5))-.14*balls,4.));d=U(d,vec2(length(p-vec3(1.55,.17,1.95))-.18*balls,4.));}
  return d;}
vec2 chip(vec3 p){
  vec3 q=p;q.y-=miss*9.+sin(flip*3.14159)*1.1;q.xz-=vec2(off*.5,off*.42);q.xz=R(yaw+flip*3.14159)*q.xz;
  q.xy-=vec2(-1.35,.05);q.xy=R(tomb*1.12)*q.xy;q.xy+=vec2(-1.35,.05);
  float body=box(q-vec3(0,.62,0),vec3(1.25,.54,.74),.06);
  vec3 e=q;e.x=abs(e.x);float cap=box(e-vec3(1.22,.62,0),vec3(.3,.58,.78),.09);
  vec3 a=p;a.x=abs(a.x);float pad=box(a-vec3(1.6,.02,0),vec3(.62,.04,.86),.03);
  float f=smin(cap,pad,.75);f=smin(f,ell(a-vec3(1.62,.03,0),vec3(.56,.17,.78)),.14);
  float base=min(cap,pad);vec2 d=vec2(body,6.);
  return U(d,vec2(f,f<base-.006?4.:(pad<cap?2.:3.)));}
vec2 map(vec3 p){
  vec3 l=p+vec3(8,0,0),r=p-vec3(8,0,0);
  float bl=box(l-vec3(0,-.5,-.15),vec3(3.1,.5,3.3),.12),br=box(r-vec3(0,-.5,0),vec3(3.5,.5,2.4),.12);
  vec2 d=vec2(min(bl,br),1.);
  if(p.x<0.){float b=box(l-vec3(0,1.,-.4),vec3(2.4,1.2,3.2),0.);if(b>.4)return U(d,vec2(b,0.));return U(d,pins(l));}
  float b=box(r-vec3(0,3.,0),vec3(3.2,3.2,2.2),0.);if(b>.4)return U(d,vec2(b,0.));return U(d,chip(r));}
vec3 nrm(vec3 p){vec2 e=vec2(.0022,-.0022);return normalize(e.xyy*map(p+e.xyy).x+e.yyx*map(p+e.yyx).x+e.yxy*map(p+e.yxy).x+e.xxx*map(p+e.xxx).x);}
float soft(vec3 r,vec3 c,vec3 u,vec3 v,vec2 h,float e){float d=dot(r,c);if(d<=0.)return 0.;vec3 p=r/d;vec2 q=vec2(dot(p,u),dot(p,v)),s=smoothstep(h+e,h-e,abs(q));return s.x*s.y;}
vec3 env(vec3 r,float g){float e=.04+g;vec3 c=mix(vec3(.05,.03,.03),mix(vec3(.62,.3,.16),vec3(.86,.8,.78),smoothstep(0.,.8,r.y)),smoothstep(-.12-g*.4,.1+g*.4,r.y))*.6;
  float t=sin(uTime*.35)*.16;
  c+=vec3(1.,.98,.95)*3.6*soft(r,normalize(vec3(-.5+t,.8,.35)),normalize(vec3(.57,0,.82)),normalize(vec3(.6,.62,-.45)),vec2(.5,.2),e);
  c+=vec3(1.,.95,.9)*2.4*soft(r,normalize(vec3(.75,.4,.5)),normalize(vec3(-.55,0,.83)),vec3(0,1,0),vec2(.16,.5),e);
  c+=vec3(1.)*1.4*soft(r,normalize(vec3(-.1,.25,-1.)),vec3(1,0,0),vec3(0,1,0),vec2(1.1,.12),e);return c;}
float shade(vec3 p,vec3 l){float t=.05,s=1.;for(int i=0;i<22;i++){float h=map(p+l*t).x;s=min(s,9.*h/t);t+=clamp(h,.04,.4);if(s<.01||t>7.)break;}return clamp(s,0.,1.);}
void main(){
  vec2 q=(gl_FragCoord.xy*2.-uRes)/min(uRes.y,uRes.x*.86);vec3 f=normalize(uTgt-uEye),x=normalize(cross(f,vec3(0,1,0))),y=cross(x,f),rd=normalize(q.x*x+q.y*y+3.4*f);
  float t=length(uEye-uTgt)-6.5,far=t+15.,m=0.,near=1.,px=1.2/(min(uRes.y,uRes.x*.86)*3.4);bool hit=false;
  t=max(t,.5);
  for(int i=0;i<110;i++){vec2 h=map(uEye+rd*t);near=min(near,h.x/(px*t));if(h.x<.0009*t*.3){hit=true;m=h.y;break;}t+=h.x*.78;if(t>far)break;}
  if(!hit){o=vec4(.05,.04,.04,1.)*clamp(1.-near,0.,1.);return;}
  vec3 p=uEye+rd*t,n=nrm(p),L=normalize(vec3(-.5,.85,.45)),al;float me=0.,g=.4;bool left=p.x<0.;vec3 c=p+vec3(left?8.:-8.,0,0);
  if(m<1.5){al=vec3(.012);g=.34;if(p.y>-.02){
      float w=1.;if(left){float k=abs(fract(c.x)-.5);w=smoothstep(.1,.12,k);w=max(w,step(c.z,1.2));w=min(w,1.);}else w=max(smoothstep(.16,.18,abs(c.z)),step(abs(c.x),2.));
      al=mix(vec3(.035),al,w);n=normalize(n+vec3(0,0,0));
      float s=0.;if(!left){vec2 a=abs(c.xz);float fr=max(a.x-2.55,a.y-1.2);s=smoothstep(.035,.015,abs(fr));if(c.x>0.)s=max(s,diode*smoothstep(.02,0.,abs(c.x-2.76)-.07)*step(a.y,1.2));}
      al=mix(al,vec3(.8),s);}
    else if(p.y<-.9)al=vec3(.02);else al=mix(vec3(.05,.035,.022),vec3(.55,.2,.06),smoothstep(.03,.01,abs(fract(p.y*4.)-.5)-.02));}
  else if(m<2.5){float cov=left?smoothstep(.1,.35,solder):1.;al=mix(vec3(.92,.32,.1),vec3(.86,.85,.84),cov);me=1.;g=.3;}
  else if(m<3.5){al=vec3(.72,.7,.68);me=1.;g=.3;}
  else if(m<4.5){float k=left?cold:0.;al=mix(vec3(.9,.89,.88),vec3(.42,.41,.41),k);me=1.;g=mix(.12,.6,k);if(k>.01)n=normalize(n+(vec3(noise(p*22.),noise(p*22.+9.),noise(p*22.+19.))-.5)*.7*k);}
  else if(m<5.5){al=vec3(.022)*(.8+.4*noise(p*30.));g=.5;}
  else{vec3 r=c;r.xz=R(flip*3.14159+yaw)*r.xz;al=mix(vec3(.42,.27,.15)*(.9+.2*noise(p*20.)),vec3(.025),diode);if(diode>.01&&tomb<.01)al=mix(al,vec3(.75),diode*smoothstep(.2,.17,abs(r.x-.62)));g=.42;}
  vec3 V=-rd,H=normalize(L+V);float nl=max(dot(n,L),0.),nv=max(dot(n,V),.02),nh=max(dot(n,H),0.),vh=max(dot(V,H),0.);
  float ao=1.;{float s=0.,k=1.;for(int i=1;i<5;i++){float h=.09*float(i);s+=(h-map(p+n*h).x)*k;k*=.72;}ao=clamp(1.-1.5*s,.15,1.);}
  float sh=nl>0.?shade(p+n*.01,L):0.;vec3 F0=mix(vec3(.045),al,me);float a=g*g,a2=a*a,d=nh*nh*(a2-1.)+1.,D=a2/(3.1416*d*d),k=(g+1.)*(g+1.)/8.,G=1./(4.*(nl*(1.-k)+k)*(nv*(1.-k)+k));
  vec3 F=F0+(1.-F0)*pow(1.-vh,5.),Fe=F0+(max(vec3(1.-g),F0)-F0)*pow(1.-nv,5.);
  vec3 col=(al*(1.-me)/3.1416+min(D*G,12.)*F)*nl*sh*3.+al*(1.-me)*mix(vec3(.6,.25,.12),vec3(1.05,.98,.95),n.y*.5+.5)*.7*ao+env(reflect(rd,n),g)*Fe*ao;
  col=col*(2.51*col+.03)/(col*(2.43*col+.59)+.14);o=vec4(pow(col,vec3(.4545)),1.);}`;
  const p = gl.createProgram();
  for (const [t, s] of [[gl.VERTEX_SHADER, "#version 300 es\nvoid main(){gl_Position=vec4(vec2(gl_VertexID==1?3.:-1.,gl_VertexID==2?3.:-1.),0.,1.);}"], [gl.FRAGMENT_SHADER, FS]]) {
    const sh = gl.createShader(t); gl.shaderSource(sh, s); gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error("joint shader: " + gl.getShaderInfoLog(sh)); gl.attachShader(p, sh);
  }
  gl.linkProgram(p); if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error("joint link: " + gl.getProgramInfoLog(p));
  gl.useProgram(p); gl.bindVertexArray(gl.createVertexArray());
  const loc = {}, u = n => loc[n] ?? (loc[n] = gl.getUniformLocation(p, n));
  return {
    size(w, h) { if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; } },
    draw(s) {
      gl.viewport(0, 0, canvas.width, canvas.height); gl.uniform2f(u("uRes"), canvas.width, canvas.height);
      const c = Math.cos(s.pitch), t = [s.x, .05, s.x < 0 ? .15 : 0];
      gl.uniform3f(u("uTgt"), ...t); gl.uniform3f(u("uEye"), t[0] + Math.sin(s.turn) * c * s.dist, t[1] + Math.sin(s.pitch) * s.dist, t[2] + Math.cos(s.turn) * c * s.dist);
      gl.uniform1f(u("uTime"), s.time);
      for (const k in s.shape) gl.uniform1f(u(k), s.shape[k]);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    },
  };
};
