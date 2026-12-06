#pragma once
#ifndef EXACT_ROUND
#define EXACT_ROUND 3
#endif
#include <algorithm>
#if EXACT_ROUND>=3
#include <exception>
#include <pthread.h>
#include <system_error>
#endif
#if defined(__aarch64__) && EXACT_ROUND>=2
#include "neon.hpp"
#endif
namespace edge_fast{
inline int jobs=1;
inline int strip_budget(){return (EXACT_ROUND>=3?4:1)*1024*1024;}
#if EXACT_ROUND>=3
class Worker{
    pthread_mutex_t lock=PTHREAD_MUTEX_INITIALIZER;pthread_cond_t cv=PTHREAD_COND_INITIALIZER;
    pthread_t worker{};void *context=nullptr;void(*task)(void*)=nullptr;
    std::exception_ptr error;bool queued=false,done=true,stop=false;
    static void *entry(void *p){static_cast<Worker*>(p)->loop();return nullptr;}
    void loop(){
        pthread_mutex_lock(&lock);
        for(;;){
            while(!queued&&!stop)pthread_cond_wait(&cv,&lock);
            if(stop){pthread_mutex_unlock(&lock);return;}
            auto fn=task;auto *p=context;queued=false;pthread_mutex_unlock(&lock);
            std::exception_ptr e;try{fn(p);}catch(...){e=std::current_exception();}
            pthread_mutex_lock(&lock);error=e;done=true;pthread_cond_signal(&cv);
        }
    }
public:
    Worker(){int e=pthread_create(&worker,nullptr,entry,this);if(e)throw std::system_error(e,std::generic_category());}
    ~Worker(){pthread_mutex_lock(&lock);stop=true;pthread_cond_signal(&cv);pthread_mutex_unlock(&lock);
        pthread_join(worker,nullptr);pthread_cond_destroy(&cv);pthread_mutex_destroy(&lock);}
    template<class F> void start(F &f){
        pthread_mutex_lock(&lock);done=false;context=&f;task=[](void *p){(*static_cast<F*>(p))();};
        queued=true;pthread_cond_signal(&cv);pthread_mutex_unlock(&lock);
    }
    void wait(){pthread_mutex_lock(&lock);while(!done)pthread_cond_wait(&cv,&lock);
        auto e=error;pthread_mutex_unlock(&lock);if(e)std::rethrow_exception(e);}
};
inline Worker& second(){static Worker w;return w;}
template<class F,class G> void pair(F f,G g){
    auto &w=second();w.start(g);try{f();}catch(...){w.wait();throw;}w.wait();
}
#endif
}
