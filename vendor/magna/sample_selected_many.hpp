// magna-perf-2026-10-19 补丁：按全局动作下标批量精确判定（不改原有任何路径）。
// sample_selected_many(handle, rng, idx: bytes[int64, count*width], width) -> bytes[float64, count*2]
// 第 j 个组合 = idx[j*width : (j+1)*width] 中 >=0 的全局动作下标（= noise.offsets[类别] + 替代项序号，
// 与 enumerate_errors / 原生抽样所用的 noise_actions 同一张表）；返回 (acceptance, error) 两个 double，
// 与 sample_file_execution(...)['statistics'] 的 acceptance / error 逐位相同（同一 contribution()）。
PyObject* sample_selected_many(PyObject*, PyObject* args) {
    try {
        PyObject *cap, *rng;
        Py_buffer buf;
        Py_ssize_t width;
        if(!PyArg_ParseTuple(args, "OOy*n", &cap, &rng, &buf, &width)) return nullptr;
        struct Release {
            Py_buffer* b;
            ~Release() { PyBuffer_Release(b); }
        } release{&buf};
        auto* owner = execution_handle(cap);
        if(!owner) return nullptr;
        if(width <= 0 || buf.len % Py_ssize_t(sizeof(int64_t) * width))
            throw std::invalid_argument("selected index buffer shape");
        size_t count = size_t(buf.len) / (sizeof(int64_t) * size_t(width));
        const int64_t* idx = static_cast<const int64_t*>(buf.buf);
        auto hooks = execution_hooks(*owner, rng);
        CompiledExperiment::ExclusiveUse use(*owner->run);
        auto& run = *owner->run;
        size_t nactions = run.noise.actions.size();
        for(size_t j = 0; j < count * size_t(width); j++)
            if(idx[j] >= int64_t(nactions)) throw std::invalid_argument("selected action index out of range");
        Object out(PyBytes_FromStringAndSize(nullptr, Py_ssize_t(count * 2 * sizeof(double))));
        double* values = reinterpret_cast<double*>(PyBytes_AS_STRING(out.p));
        native_work([&]() {
            SignalCheck signals;
            for(size_t j = 0; j < count; j++) {
                FileNoiseDraw selected;
                for(Py_ssize_t k = 0; k < width; k++)
                    if(idx[j * size_t(width) + size_t(k)] >= 0) selected.selected.push_back(idx[j * size_t(width) + size_t(k)]);
                auto result = run.sample(hooks, noise_actions(run.noise, selected));
                auto c = result.contribution();
                values[2 * j] = c.values.size() > 0 && c.values[0].ordinary ? *c.values[0].ordinary : NAN;
                values[2 * j + 1] = c.values.size() > 1 && c.values[1].ordinary ? *c.values[1].ordinary : NAN;
                signals();
            }
            return 0;
        });
        return Py_NewRef(out.p);
    } catch(...) { return execution_error(); }
}
