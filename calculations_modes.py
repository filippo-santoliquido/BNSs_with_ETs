
fig, axs = plt.subplots(2, 7, figsize=(25, 10), sharex=True, sharey=True)
for i_v, v in enumerate(versions):
    
    for i_c, c in enumerate(configurations):

        
        result_file = f'ET_{c}_v{v}/BNS_result.json'
        result = bilby.core.result.read_in_result(result_file)

        post = result.posterior
        width = 0.4
        height = 0.3
        filt = np.logical_and(
            abs(post['ra'] - result_subset.injection_parameters['ra']) < width,
            abs(post['dec'] - result_subset.injection_parameters['dec']) < height,
        )
        axs[i_c, i_v].scatter(post['ra'][filt], post['dec'][filt], label='inside')
        axs[i_c, i_v].scatter(post['ra'][~filt], post['dec'][~filt], label='outside')
        rect = patches.Rectangle(
            xy=(result_subset.injection_parameters['ra']-width,result_subset.injection_parameters['dec']-height),
            width=width*2,
            height=height*2,
            fill=False,
        )
        axs[i_c, i_v].add_patch(rect)
        if i_c > 0:
            axs[i_c, i_v].set_xlabel('ra')
        if i_v < 1:
            axs[i_c, i_v].set_ylabel('dec')

        axs[i_c, i_v].set_title(f'ET_{c}_v{v}, \n {sum(filt)/len(filt):.1%} in main mode', fontsize='x-small')
plt.savefig('percentage_in_mode.png')
