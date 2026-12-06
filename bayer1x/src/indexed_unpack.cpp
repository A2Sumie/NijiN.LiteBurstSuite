// Read a Nikon HE/HE* frame once, preserve its full inverse-transform support, and stream the active CFA to DNG.
#include "indexed_packet.hpp"
#include <algorithm>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace n = nijinwvdc;
static void check(bool ok,const std::string& s){if(!ok)throw std::runtime_error(s);}
struct Map {
    void* p;size_t len;
    Map(int fd,size_t n):p(mmap(nullptr,n,PROT_READ,MAP_PRIVATE,fd,0)),len(n){
        check(p!=MAP_FAILED,"cannot map NEF");++direct_io::stats.maps;
    }
    ~Map(){munmap(p,len);}
    Map(const Map&)=delete;
};

static void convert(const char* input,const char* output,int rows,int threads){
    check(rows>0 && rows<=4096,"band height out of range");
    std::unique_ptr<FILE,decltype(&std::fclose)> file(std::fopen(input,"rb"),&std::fclose);
    check(bool(file),"cannot open input");int fd=fileno(file.get());struct stat st{},out{};
    check(!fstat(fd,&st)&&st.st_size>0,"cannot size NEF");
    check(stat(output,&out)!=0||out.st_dev!=st.st_dev||out.st_ino!=st.st_ino,"output aliases input");
    int x,y,w,h;std::string err;std::vector<uint8_t> head;std::unique_ptr<direct_io::Packet> packet;
    {
        Map map(fd,size_t(st.st_size));auto data=static_cast<const uint8_t*>(map.p);n::MediaReader reader;
        check(reader.open_memory(data,map.len,err),err);
        check(reader.codec_family()==n::CodecFamily::TicoRaw&&reader.frame_count()==1,"single Nikon TicoRAW NEF required");
        n::NevFrameMeta m;check(reader.read_frame_packet(0,m,nullptr,err),err);
        const size_t off=m.codestream_offset,bytes=m.codestream_size;
        check(bytes&&off<=map.len&&bytes<=map.len-off,"bad NEF codestream extent");
        packet=std::make_unique<direct_io::Packet>(fd,off,data+off,bytes);const auto& hdr=packet->header;
        x=m.has_crop?m.crop[0]:0;y=m.has_crop?m.crop[1]:0;
        w=m.has_crop?m.crop[2]:hdr.width;h=m.has_crop?m.crop[3]:hdr.height;
        check(w>0&&h>0&&x+w<=hdr.width&&y+h<=hdr.height,"active frame exceeds codestream");
        n::DngWriteOptions tag;n::build_dng_options_from_clip_and_frame(reader.clip_info(),m,hdr,true,0,tag);
        tag.width=w;tag.height=h;tag.has_crop=false;
        for(int j=0;j<2;j++)for(int i=0;i<2;i++)tag.cfa_pattern[j*2+i]=m.cfa_pattern[((y+j)&1)*2+((x+i)&1)];
        check(n::build_cfa_dng_header(tag,head,err),err);
    }
    const int cap=std::min(rows,h);std::vector<uint16_t> dst(size_t(cap)*w);
    std::string tmp=std::string(output)+".XXXXXX";int outfd=mkstemp(tmp.data());check(outfd>=0,"open temporary output");
    FILE* f=fdopen(outfd,"wb");
    if(!f){close(outfd);unlink(tmp.c_str());throw std::runtime_error("fdopen");}
    try{
        check(std::fwrite(head.data(),1,head.size(),f)==head.size(),"write DNG header");
        for(int r=0;r<h;r+=cap){
            const int count=std::min(cap,h-r);
            packet->band(x,y+r,w,count,dst.data(),r+count<h?y+r+count:-1,8u<<20,threads);
            const size_t samples=size_t(w)*count;
            check(std::fwrite(dst.data(),sizeof(uint16_t),samples,f)==samples,"write CFA band");
        }
        const int rc=std::fclose(f);f=nullptr;check(!rc,"close output");
        check(!std::rename(tmp.c_str(),output),"replace output");
    }catch(...){if(f)std::fclose(f);unlink(tmp.c_str());throw;}
    direct_io::stats.emit();
    std::printf("unpack %dx%d band=%d threads=%d\n",w,h,rows,threads);
}
int main(int argc,char** argv){
    if(argc<3||argc>5){std::fprintf(stderr,"usage: z8-unpack input.NEF output.DNG [band_rows [threads]]\n");return 2;}
    try{
        int rows=768, threads=2;
        if(argc>=4){size_t end;rows=std::stoi(argv[3],&end);check(!argv[3][end],"invalid band height");}
        if(argc>=5){size_t end;threads=std::stoi(argv[4],&end);check(!argv[4][end]&&threads>=1&&threads<=64,"invalid thread count");}
        convert(argv[1],argv[2],rows,threads);return 0;
    }catch(const std::exception& e){std::fprintf(stderr,"z8-unpack: %s\n",e.what());return 1;}
}
