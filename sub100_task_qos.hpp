#pragma once
#include <functional>
#include <thread>
#include <tuple>
#include <type_traits>
#include <utility>
#ifdef __APPLE__
#include <pthread/qos.h>
#endif
namespace hqp {
#ifdef __APPLE__
struct WorkerClass {
    qos_class_t cls=QOS_CLASS_UNSPECIFIED;int relative=0;
    WorkerClass(){pthread_get_qos_class_np(pthread_self(),&cls,&relative);}
    void set() const {if(cls!=QOS_CLASS_UNSPECIFIED)pthread_set_qos_class_self_np(cls,relative);}
};
template<class Base> class WithCallerClass : public Base {
public:
    WithCallerClass()=default;
    WithCallerClass(WithCallerClass&&) noexcept=default;
    WithCallerClass& operator=(WithCallerClass&&) noexcept=default;
    template<class F,class... A> requires(!std::is_same_v<std::decay_t<F>,WithCallerClass>)
    explicit WithCallerClass(F&& f,A&&... args):
        Base([q=WorkerClass{},cb=std::forward<F>(f),params=std::make_tuple(std::forward<A>(args)...)]() mutable {
            q.set();std::apply(std::move(cb),std::move(params));
        }){}
};
using Thread=WithCallerClass<std::thread>;
using Joining=WithCallerClass<std::jthread>;
#else
struct WorkerClass { void set() const {} };
using Thread=std::thread;using Joining=std::jthread;
#endif
}
